"""用固定二维向量，逐项检查同一句话中各位置的注意力和词表分数。"""

import argparse
import math


VECTORS = {"我": (1, 0), "爱": (0, 1), "学": (1, 1), "习": (2, 0), "画": (0, 2)}


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def attention_row(vectors, position, causal):
    query = vectors[position]
    scores = [
        dot(query, key) / math.sqrt(len(query))
        if not causal or column <= position else -math.inf
        for column, key in enumerate(vectors)
    ]
    peak = max(scores)
    exponentials = [math.exp(score - peak) for score in scores]
    denominator = sum(exponentials)
    weights = [value / denominator for value in exponentials]
    hidden = [
        sum(weight * vector[axis] for weight, vector in zip(weights, vectors))
        for axis in range(len(query))
    ]
    return scores, weights, hidden


def forward(sentence, causal):
    vectors = [VECTORS[char] for char in sentence]
    logits = []
    for position in range(len(vectors)):
        _, _, hidden = attention_row(vectors, position, causal)
        logits.append([dot(hidden, embedding) for embedding in VECTORS.values()])
    return logits


def numbers(values):
    return "  ".join(f"{value:.4f}" for value in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unmasked", action="store_true", help="去掉因果掩码作对照")
    args = parser.parse_args()
    causal = not args.unmasked
    sentence, alternate = "我爱学习", "我爱学画"
    vectors = [VECTORS[char] for char in sentence]
    scores, weights, hidden = attention_row(vectors, 2, causal)
    print(f"原句={sentence}，对照={alternate}，因果掩码={'开' if causal else '关'}")
    print("位置次序：" + "  ".join(sentence))
    print("学的注意力分数：" + numbers(scores))
    print("学的注意力权重：" + numbers(weights))
    print("学的加权输出：" + numbers(hidden))
    assert math.isclose(sum(weights), 1.0)

    original = forward(sentence, causal)
    changed = forward(alternate, causal)
    print("词表次序：" + "  ".join(VECTORS))
    print("原句在学处的词表分数：" + numbers(original[2]))
    print("对照在学处的词表分数：" + numbers(changed[2]))
    differences = [
        max(abs(left - right) for left, right in zip(before, after))
        for before, after in zip(original, changed)
    ]
    print("各位置两句词表分数的最大绝对差：" + numbers(differences))
    if causal:
        assert all(delta < 1e-12 for delta in differences[:3])
        assert differences[3] > 0
    else:
        assert differences[2] > 0


if __name__ == "__main__":
    main()
