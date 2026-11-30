"""从 237 万步低学习率存档续训，在之前的两组固定棋盘上比较胜率。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from minesweeper import CHECKPOINT_DIR, RESULTS_DIR, model
from minesweeper_compare_rates import HOLDOUT_SEED, REPORT as COMPARISON_REPORT, path_for, restore
from minesweeper_experiment import (
    BATCH_SIZE, EVALUATION_GAMES, PLATEAU_INTERVAL, REPLAY_PER_BATCH, SEED,
    SELF_PLAY_INTERVAL, evaluate, make_games, save_checkpoint, save_report,
)
from minesweeper_priority_training import PRIORITY_PER_BATCH, SELF_PLAY_GAMES, train_priority_steps


START = 2_370_000
END = START + 300_000
RATE = 0.00005
SOURCE = path_for(RATE, "checkpoint")
CHECKPOINT = CHECKPOINT_DIR / "minesweeper_low_rate_2670k_checkpoint.npz"
BEST = CHECKPOINT_DIR / "minesweeper_low_rate_2670k_best.npz"
REPORT = RESULTS_DIR / "minesweeper_low_rate_2670k_results.json"


def fixed_games():
    original_seed = np.random.SeedSequence(SEED).spawn(3)[2]
    return tuple(make_games(np.random.default_rng(seed), EVALUATION_GAMES)
                 for seed in (original_seed, HOLDOUT_SEED))


def run(*, source=SOURCE, start=START, end=END, rate=RATE, interval=PLATEAU_INTERVAL,
        prefix=None, best_both=False):
    stem = prefix or "minesweeper_low_rate_2670k"
    checkpoint = CHECKPOINT_DIR / f"{stem}_checkpoint.npz"
    best_file = CHECKPOINT_DIR / f"{stem}_best.npz"
    report_file = RESULTS_DIR / f"{stem}_results.json"
    if end <= start or interval <= 0 or (end - start) % interval or rate <= 0:
        raise ValueError("训练步数必须是正数且能按评估间隔整分，学习率必须为正")
    if source.resolve() in {checkpoint, best_file}:
        raise ValueError("输出文件与起点存档同名")
    original, second = fixed_games()
    resume = checkpoint.exists()
    path = checkpoint if resume else source
    step, failures, history, dataset, pool, learner, generators = restore(path, rate, original)
    second_result = evaluate(second, learner.predict, diagnose=True)
    last = history["checkpoints"][-1]
    if resume:
        report = history
        if (report["source"], report["start"], report["end"], report["learning_rate"],
            report["evaluation_interval"], report.get("best_requires_both_gains", False)) != (
            source.name, start, end, rate, interval, best_both
        ):
            raise ValueError("续跑配置与现有输出存档不一致")
        if last["second"] != second_result:
            raise ValueError("第二组固定棋盘的胜场或诊断与续跑记录不符")
    else:
        if "second" in last:
            matches_second = second_result == last["second"]
        else:
            previous = json.loads(COMPARISON_REPORT.read_text())
            matches_second = second_result["wins"] == previous["holdout"]["wins"][str(history["learning_rate"])]
        if step != start or not matches_second:
            raise ValueError("起点步数或第二组起点胜场与此前对照实验不符")
        row = dict(last, second=second_result, combined_wins=last["wins"] + second_result["wins"],
                   both_improved=False)
        report = dict(
            source=source.name, start=start, end=end, learning_rate=rate,
            cpu_threads=torch.get_num_threads(), evaluation_interval=interval,
            best_requires_both_gains=best_both,
            original_board_seed=SEED, original_board_spawn_index=2, second_board_seed=HOLDOUT_SEED,
            fresh_per_batch=BATCH_SIZE - REPLAY_PER_BATCH,
            replay_per_batch=REPLAY_PER_BATCH - PRIORITY_PER_BATCH, priority_per_batch=PRIORITY_PER_BATCH,
            self_play_interval=SELF_PLAY_INTERVAL, games_per_round=SELF_PLAY_GAMES,
            checkpoints=[row], best=row,
        )
    save_report(report_file, report)
    print(f"{step:,} 步复测：{last['wins']}、{second_result['wins']} 胜；"
          f"CPU {torch.get_num_threads()} 线程，学习率 {rate:g}", flush=True)

    baseline = report["checkpoints"][0]
    for current, failures in train_priority_steps(
        range(step + 1, end + 1), learner, dataset, pool, failures, *generators[1:],
    ):
        if (current - start) % interval:
            if current % 10_000 == 0:
                print(f"{current:,} 步", flush=True)
            continue
        row = evaluate(original, learner.predict, diagnose=True)
        second_result = evaluate(second, learner.predict, diagnose=True)
        row.update(
            second=second_result, combined_wins=row["wins"] + second_result["wins"],
            updates=current, failed_training_games=failures,
            replay_states=dataset.size, priority_cases=pool.size,
        )
        report["checkpoints"].append(row)
        row["both_improved"] = row["wins"] > baseline["wins"] and second_result["wins"] > baseline["second"]["wins"]
        learner.copy_state_to(model)
        extra = {"priority_cases": pool.rows[:pool.size]}
        if (not best_both or row["both_improved"]) and row["combined_wins"] > report["best"]["combined_wins"]:
            report["best"] = row
            save_checkpoint(best_file, current, dataset, failures, generators, report, extra_arrays=extra)
        save_checkpoint(checkpoint, current, dataset, failures, generators, report, extra_arrays=extra)
        save_report(report_file, report)
        print(f"{current:,} 步：{row['wins']}、{second_result['wins']} 胜；"
              f"合计 {row['combined_wins']}/2000，专项池 {pool.size:,}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--start", type=int, default=START)
    parser.add_argument("--end", type=int, default=END)
    parser.add_argument("--rate", type=float, default=RATE)
    parser.add_argument("--interval", type=int, default=PLATEAU_INTERVAL)
    parser.add_argument("--prefix")
    parser.add_argument("--best-both", action="store_true", help="仅在两组都超过起点时更新最佳存档")
    run(**vars(parser.parse_args()))
