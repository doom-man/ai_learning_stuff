"""沿“我爱学”末位置的一项损失，手算并核对一个输出权重的更新。"""

import torch
from torch.nn import functional as F

from model import HEADS, WIDTH, TinyGPT, read_corpus


def main():
    torch.set_num_threads(1)
    torch.manual_seed(251)
    _, _, chars = read_corpus()
    model = TinyGPT(len(chars)).double()
    ids = {char: index for index, char in enumerate(chars)}
    inputs = torch.tensor([[ids[c] for c in "我爱学"]])
    labels = torch.tensor([ids[c] for c in "爱学习"])
    hidden = model.hidden(inputs)
    logits = model.head(hidden)[0]
    losses = F.cross_entropy(logits, labels, reduction="none")
    print(f"词表 {len(chars)} 字；输入 {list(inputs.shape)}；隐藏 {list(hidden.shape)}；两头各 {WIDTH // HEADS} 维；输出 {list(logits.unsqueeze(0).shape)}")
    for char, target, loss in zip("我爱学", "爱学习", losses):
        print(f"{char} → {target}：损失 {loss.item():.6f}")

    # 通常训练会对各位置取平均。这里单取末位置，便于手算。
    last_loss = losses[-1]
    last_loss.backward()
    target = ids["习"]
    h0 = hidden[0, -1, 0].item()
    p = logits[-1].softmax(dim=-1)[target].item()
    expected = (p - 1) * h0
    grad = model.head.weight.grad[target, 0].item()
    assert abs(expected - grad) < 1e-10
    old_weight = model.head.weight[target, 0].item()
    learning_rate = 0.1
    with torch.no_grad():
        # 只更新一个标量，使得前后两次前向的差别可以单独解释。
        model.head.weight[target, 0] -= learning_rate * grad
        new_weight = model.head.weight[target, 0].item()
        new_logits = model(inputs)[0, -1]
        new_loss = -new_logits.log_softmax(0)[target].item()
        new_prob = new_logits.softmax(0)[target].item()
    assert new_loss < last_loss.item()
    print(f"末位置 h[0]={h0:.6f}，p(习)={p:.6f}")
    print(f"手算梯度={expected:.6f}，自动微分={grad:.6f}")
    print(f"学习率 {learning_rate}；选中权重 {old_weight:.6f} → {new_weight:.6f}")
    print(f"更新后 p(习)={new_prob:.6f}，末位置损失={new_loss:.6f}")


if __name__ == "__main__":
    main()
