"""在独立的教学文档上比较二元模型与微型 GPT，并逐字采样。"""

import argparse
import math
from collections import Counter
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "week03"))
from model import CONTEXT, TinyGPT, read_corpus


def make_batch(documents, ids):
    inputs, targets = [], []
    for doc in documents:
        tokens = [ids[char] for char in doc]
        # 在每篇文档内切窗口。每个真实标签恰好计数一次。
        for start in range(0, len(tokens) - 1, CONTEXT):
            window = tokens[start:start + CONTEXT + 1]
            padding = CONTEXT + 1 - len(window)
            # 右侧补齐。因果掩码保证左侧真实位置看不到补齐值。
            inputs.append(window[:-1] + [0] * padding)
            targets.append(window[1:] + [-100] * padding)
    return torch.tensor(inputs), torch.tensor(targets)


def average_loss(model, batch):
    inputs, targets = batch
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)


def bigram_loss(train, valid, vocab_size):
    pairs, contexts = Counter(), Counter()
    for doc in train:
        pairs.update(zip(doc, doc[1:]))
        contexts.update(doc[:-1])
    total_loss, n_tokens = 0.0, 0
    for doc in valid:
        for current, target in zip(doc, doc[1:]):
            probability = (pairs[current, target] + 1) / (contexts[current] + vocab_size)
            total_loss -= math.log(probability)
            n_tokens += 1
    return total_loss / n_tokens


@torch.no_grad()
def sample(model, prompt, chars, ids, temperature, seed, max_new=18):
    tokens = [ids[char] for char in prompt]
    generator = torch.Generator().manual_seed(seed)
    for _ in range(max_new):
        inputs = torch.tensor([tokens[-CONTEXT:]])
        logits = model(inputs)[0, -1]
        probs = (logits / temperature).softmax(dim=0)
        next_id = torch.multinomial(probs, num_samples=1, generator=generator).item()
        tokens.append(next_id)
        if chars[next_id] == "。":
            break
    return "".join(chars[i] for i in tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=60, help="Adam 全批量更新次数")
    parser.add_argument("--seed", type=int, default=251, help="模型初始化种子及采样种子的起点")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps 至少为 1")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    train_docs, valid_docs, chars = read_corpus()
    ids = {char: i for i, char in enumerate(chars)}
    train = make_batch(train_docs, ids)
    valid = make_batch(valid_docs, ids)
    print(f"训练 {len(train_docs)} 篇/{(train[1] != -100).sum().item()} 个标签，验证 {len(valid_docs)} 篇/{(valid[1] != -100).sum().item()} 个标签，词表 {len(chars)} 字")
    print(f"加一平滑二元模型：验证损失 {bigram_loss(train_docs, valid_docs, len(chars)):.4f}")
    model = TinyGPT(len(chars))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for step in range(args.steps + 1):
        if step in (0, 10, 30, args.steps):
            model.eval()
            with torch.no_grad():
                print(f"第 {step:3d} 步：训练损失 {average_loss(model, train):.4f}，验证损失 {average_loss(model, valid):.4f}")
        if step < args.steps:
            model.train()
            optimizer.zero_grad()
            loss = average_loss(model, train)
            loss.backward()
            optimizer.step()
    model.eval()
    for temperature in (0.65, 1.20):
        generated = sample(model, "我爱", chars, ids, temperature, args.seed + 1)
        print(f"温度 {temperature:.2f}：{generated}")


if __name__ == "__main__":
    main()
