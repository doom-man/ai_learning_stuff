"""两个 Transformer 块的字符级因果语言模型，两周共用。"""

import json
from pathlib import Path

import torch
from torch import nn

CONTEXT = 12
WIDTH = 16
HEADS = 2


def read_corpus():
    data = json.loads(Path(__file__).with_name("corpus.json").read_text(encoding="utf-8"))
    train, valid = data["train"], data["valid"]
    if set(train) & set(valid):
        raise ValueError("同一文档出现在训练集和验证集。")
    chars = sorted(set("".join(train)))
    if set("".join(valid)) - set(chars):
        raise ValueError("当前教学实验使用封闭字表，验证集含有训练字表以外的字。")
    return train, valid, chars


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.LayerNorm(WIDTH)
        self.attention = nn.MultiheadAttention(WIDTH, HEADS, dropout=0.0, batch_first=True)
        self.mlp_norm = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, WIDTH * 2), nn.GELU(), nn.Linear(WIDTH * 2, WIDTH))

    def forward(self, x, mask):
        normalized = self.attn_norm(x)
        attended, _ = self.attention(normalized, normalized, normalized, attn_mask=mask, need_weights=False)
        x = x + attended
        return x + self.mlp(self.mlp_norm(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.tokens = nn.Embedding(vocab_size, WIDTH)
        self.positions = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.final_norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, vocab_size, bias=False)
        # True 表示不可见。对角线上方是相对于当前位置的未来。
        self.register_buffer("mask", torch.ones(CONTEXT, CONTEXT, dtype=torch.bool).triu(1))

    def hidden(self, tokens):
        length = tokens.size(1)
        x = self.tokens(tokens) + self.positions(torch.arange(length, device=tokens.device))
        for block in self.blocks:
            x = block(x, self.mask[:length, :length])
        return self.final_norm(x)

    def forward(self, tokens):
        return self.head(self.hidden(tokens))
