"""A small causal transformer that imitates how ColSmol-500M turns a question into token vectors."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.n1, self.n2 = heads, nn.RMSNorm(d, eps=1e-6), nn.RMSNorm(d, eps=1e-6)
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 3 * d, bias=False), nn.Linear(3 * d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)      # causal like the teacher, so padding on the right is harmless
        x = x + self.out(a.transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.silu(self.up(self.n2(x))))


class Student(nn.Module):
    def __init__(self, vocab, emb=128, d=256, layers=4, heads=4, max_len=80):
        super().__init__()
        self.cfg = dict(vocab=vocab, emb=emb, d=d, layers=layers, heads=heads, max_len=max_len)
        self.emb, self.proj = nn.Embedding(vocab, emb), nn.Linear(emb, d, bias=False)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm, self.head = nn.RMSNorm(d, eps=1e-6), nn.Linear(d, 128, bias=False)

    def forward(self, ids):
        x = self.proj(self.emb(ids)) + self.pos.weight[:ids.shape[1]]
        for b in self.blocks: x = b(x)
        return F.normalize(self.head(self.norm(x)), dim=-1)
