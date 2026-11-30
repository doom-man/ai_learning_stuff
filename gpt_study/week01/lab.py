"""逐字构造训练对，再对「学」的两个候选字做一次梯度更新。"""

import argparse
from collections import Counter, defaultdict
import math
import random


CORPUS = ("我爱学习", "我爱学画", "我爱学习", "你也学画")
CANDIDATES = ("习", "画")


def next_char_counts(sentences):
    counts = defaultdict(Counter)
    for sentence in sentences:
        for current, following in zip(sentence, sentence[1:]):
            counts[current][following] += 1
    return counts


def complete(counts, prefix, seed, max_new_chars=8):
    rng = random.Random(seed)
    text = prefix
    for _ in range(max_new_chars):
        row = counts.get(text[-1])
        if not row:
            break
        char = rng.choices(list(row), weights=list(row.values()), k=1)[0]
        text += char
    return text


def log_probabilities(logits):
    peak = max(logits)
    log_sum = math.log(sum(math.exp(score - peak) for score in logits))
    return [score - peak - log_sum for score in logits]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=CANDIDATES, default="习", help="梯度练习的标签")
    parser.add_argument("--rate", type=float, default=0.4, help="梯度练习的学习率")
    parser.add_argument("--seed", type=int, default=251, help="二元模型续写的随机种子")
    args = parser.parse_args()
    if not math.isfinite(args.rate) or args.rate < 0:
        parser.error("学习率需要是非负有限数")

    sentence = CORPUS[0]
    print("语料：" + " / ".join(CORPUS))
    print("输入：" + " ".join(sentence[:-1]))
    print("标签：" + " ".join(sentence[1:]))
    counts = next_char_counts(CORPUS)
    row = counts["学"]
    total = sum(row.values())
    print("\n二元计数模型")
    for char, count in row.items():
        print(f"P({char}|学) = {count}/{total} = {count / total:.4f}")
    print(f"从「我」续写（种子 {args.seed}）：{complete(counts, '我', args.seed)}")

    print(f"\n两类输出层的一步梯度更新，标签={args.target}，学习率={args.rate:g}")
    target_index = CANDIDATES.index(args.target)
    logits = [0.0] * len(CANDIDATES)
    before = log_probabilities(logits)
    gradient = [
        math.exp(log_p) - int(index == target_index)
        for index, log_p in enumerate(before)
    ]
    updated = [score - args.rate * delta for score, delta in zip(logits, gradient)]
    after = log_probabilities(updated)
    print("候选    旧分数      梯度      新分数    新概率")
    for index, char in enumerate(CANDIDATES):
        print(f"{char}    {logits[index]:8.4f}  {gradient[index]:8.4f}  "
              f"{updated[index]:8.4f}  {math.exp(after[index]):8.4f}")
    print(f"正确字的交叉熵：{-before[target_index]:.4f} → {-after[target_index]:.4f}")
    for stage, log_probs in (("更新前", before), ("更新后", after)):
        mean_loss = -sum(row[char] * log_p for char, log_p in zip(CANDIDATES, log_probs)) / total
        print(f"{stage}全部 {total} 条「学」样本的平均损失：{mean_loss:.4f}")


if __name__ == "__main__":
    main()
