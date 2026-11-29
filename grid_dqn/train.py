"""One DQN episode on the 16 intersections of a 3-by-3 grid. Python 3.10+."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random


GOAL = (3, 3)
MOVES = [(1, 0), (0, 1), (-1, 0), (0, -1)]
NAMES = ["右", "上", "左", "下"]
GAMMA, LR, EPSILON = 0.9, 0.01, 0.65
HIDDEN, SYNC_EVERY, STEP_LIMIT = 8, 4, 80
DEFAULT_SEED = 251


def legal(state):
    x, y = state
    return [a for a, (dx, dy) in enumerate(MOVES)
            if 0 <= x + dx <= GOAL[0] and 0 <= y + dy <= GOAL[1]]


@dataclass(frozen=True)
class Experience:
    state: tuple
    action: int
    reward: int
    next_state: tuple
    done: bool


class Network:
    def __init__(self, rng):
        def matrix(rows, cols):
            return [[rng.uniform(-0.4, 0.4) for _ in range(cols)] for _ in range(rows)]

        self.w1 = matrix(HIDDEN, 2)
        self.b1 = [0.1] * HIDDEN
        self.w2 = matrix(len(MOVES), HIDDEN)
        self.b2 = [0.0] * len(MOVES)

    def forward(self, state):
        x, y = state[0] / GOAL[0], state[1] / GOAL[1]
        h = [max(0.0, w[0]*x + w[1]*y + b) for w, b in zip(self.w1, self.b1)]
        q = [sum(w*v for w, v in zip(row, h)) + b for row, b in zip(self.w2, self.b2)]
        return (x, y), h, q

    def update(self, exp, target_q):
        inputs, h, q = self.forward(exp.state)
        a = exp.action
        error = q[a] - target_q  # derivative of 0.5 * (prediction - target)^2
        for j, activation in enumerate(h):
            hidden_grad = error * self.w2[a][j] if activation > 0 else 0.0
            self.w2[a][j] -= LR * error * activation
            for k, value in enumerate(inputs):
                self.w1[j][k] -= LR * hidden_grad * value
            self.b1[j] -= LR * hidden_grad
        self.b2[a] -= LR * error
        return q[a], self.forward(exp.state)[2][a], 0.5 * error**2


def run(seed):
    # Separate streams make the action, sample and initialization draws independent.
    policy_rng, replay_rng = Random(seed), Random(seed + 1)
    online = Network(Random(seed + 2))
    target = deepcopy(online)
    pool, frames = [], []
    state = (0, 0)
    for step in range(1, STEP_LIMIT + 1):
        choices = legal(state)
        explore = policy_rng.random() < EPSILON
        if explore:
            action = policy_rng.choice(choices)
        else:
            scores = online.forward(state)[2]
            action = max(choices, key=scores.__getitem__)
        dx, dy = MOVES[action]
        next_state = state[0] + dx, state[1] + dy
        done = next_state == GOAL
        exp = Experience(state, action, 9 if done else -1, next_state, done)
        pool.append(exp)

        index = replay_rng.randrange(len(pool))  # uniform; batch size = 1
        sample = pool[index]
        next_best = None
        best_action = None
        next_scores = None
        next_legal = []
        if not sample.done:
            next_scores = target.forward(sample.next_state)[2]
            next_legal = legal(sample.next_state)
            best_action = max(next_legal, key=next_scores.__getitem__)
            next_best = next_scores[best_action]
        target_q = sample.reward if sample.done else sample.reward + GAMMA * next_best
        before, after, loss = online.update(sample, target_q)
        sync = step % SYNC_EVERY == 0
        if sync:
            target = deepcopy(online)
        frames.append(dict(s=state, a=NAMES[action], n=next_state, r=exp.reward,
                           explore=explore, sample=index+1, next_best=next_best,
                           next_scores=next_scores, next_legal=next_legal, best_action=best_action,
                           target=target_q, before=before, after=after, loss=loss, sync=sync))
        if done:
            break
        state = next_state
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--html", type=Path, help="Save an interactive replay using replay-template.html")
    args = parser.parse_args()
    frames = run(args.seed)
    print("步   环境经历                          奖励   回放编号    目标     Q更新前 → 更新后    下一位置的最高合法动作")
    for i, f in enumerate(frames, 1):
        next_action = "终点" if f["best_action"] is None else NAMES[f["best_action"]]
        print(f"{i:2}   {f['s']} {f['a']} → {f['n']}      {f['r']:+3}       "
              f"#{f['sample']:<3}  {f['target']:7.3f}   {f['before']:7.3f} → {f['after']:.3f}    {next_action}")
    total = sum(f["r"] for f in frames)
    end = "到达出口" if frames[-1]["n"] == GOAL else "达到步数上限"
    print(f"seed={args.seed}  学习率={LR}  {end}  步数={len(frames)}  回报（不折扣）={total}")
    if args.html:
        template = Path(__file__).with_name("replay-template.html").read_text(encoding="utf-8")
        # Open the documented teaching example on its sampled transition.
        open_at = 3 if args.seed == DEFAULT_SEED else len(frames)
        data = json.dumps({"seed": args.seed, "learning_rate": LR, "gamma": GAMMA, "actions": NAMES,
                           "open_at": open_at, "frames": frames}, ensure_ascii=False)
        args.html.write_text(template.replace("__TRAINING_DATA__", data), encoding="utf-8")


if __name__ == "__main__":
    main()
