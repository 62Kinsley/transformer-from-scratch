"""
一个迷你 Transformer 的真实训练演示（只用来理解原理，不是作业代码）。
运行: python demo_transformer.py
"""
import math

import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
np.set_printoptions(precision=2, suppress=True)

# ===== 0. 准备数据：用作业同款的 GPT-2 tokenizer 把句子变成 token id =====
enc = tiktoken.get_encoding("gpt2")
text = "I love eating apples"
ids = enc.encode(text)
print("原句:", text)
print("tokens:", [enc.decode([i]) for i in ids])
print("ids:   ", ids)

x_ids = torch.tensor([ids])          # (B, S) = (1, 句子长度)
B, S = x_ids.shape
V = enc.n_vocab                      # 词表大小 50257
d, H = 8, 2                          # 向量维度 8，2 个 head
hd = d // H                          # 每个 head 4 维

# ===== 模型参数（真实作业里它们分别放在 4 个类里） =====
tok_emb = nn.Embedding(V, d)         # DecoderLM: token embedding 表 (50257, 8)
pos_emb = nn.Embedding(16, d)        # DecoderLM: 位置 embedding 表
qkv = nn.Linear(d, 3 * d)            # MultiHeadAttention: 算 Q, K, V
proj = nn.Linear(d, d)               # MultiHeadAttention: 输出投影
ff = nn.Sequential(                  # FeedForward: 8 -> 32 -> 8
    nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)
)
ln1, ln2, ln_f = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

modules = [tok_emb, pos_emb, qkv, proj, ff, ln1, ln2, ln_f]
params = [p for m in modules for p in m.parameters()]
opt = torch.optim.AdamW(params, lr=1e-2)

mask = torch.tril(torch.ones(S, S, dtype=torch.bool))   # 下三角：只能看前面


def forward(ids, verbose=False):
    # ---- 1. Embedding：查表 + 加位置 ----
    x = tok_emb(ids) + pos_emb(torch.arange(ids.shape[1]))
    if verbose:
        print("\n[1] embedding 后 x 的形状:", tuple(x.shape), "  (B, S, d)")

    # ---- 2. Masked Multi-Head Attention ----
    h = ln1(x)
    q, k, v = qkv(h).split(d, dim=-1)
    q, k, v = [t.view(B, S, H, hd).transpose(1, 2) for t in (q, k, v)]
    if verbose:
        print("[2] 拆成多个 head 后 q 的形状:", tuple(q.shape), "  (B, H, S, hd)")

    att = q @ k.transpose(-2, -1) / math.sqrt(hd)       # (B, H, S, S) 分数
    att = att.masked_fill(~mask, float("-inf"))         # 挡住未来
    att = F.softmax(att, dim=-1)                        # 每行加起来 = 1
    if verbose:
        print("[3] head 0 的 attention 权重（第 i 行 = 第 i 个 token 看每个 token 的比例）:")
        print(att[0, 0].detach().numpy())

    out = (att @ v).transpose(1, 2).reshape(B, S, d)    # 合并 head
    x = x + proj(out)                                   # 残差 (Add)

    # ---- 3. Feed Forward ----
    x = x + ff(ln2(x))                                  # 残差 (Add)
    if verbose:
        print("[4] 经过一个 DecoderBlock 后:", tuple(x.shape))

    # ---- 4. 输出：和词表里每个词打分（weight tying: 用同一张 embedding 表）----
    logits = ln_f(x) @ tok_emb.weight.T                 # (B, S, V)
    if verbose:
        print("[5] logits 的形状:", tuple(logits.shape), "  (B, S, 词表大小)")
    return logits


def show_predictions(logits):
    pred = logits[0].argmax(-1)
    for i in range(S - 1):
        seen = enc.decode(ids[: i + 1])
        guess = enc.decode([pred[i].item()])
        answer = enc.decode([ids[i + 1]])
        print(f"    看到 {seen!r:22} → 猜 {guess!r:14} 正确答案 {answer!r}")


# ===== 训练循环 =====
for step in range(101):
    logits = forward(x_ids, verbose=(step == 0))

    # loss：位置 i 的输出去预测第 i+1 个 token（错开一位）
    loss = F.cross_entropy(
        logits[:, :-1].reshape(-1, V),   # 去掉最后一个位置的预测
        x_ids[:, 1:].reshape(-1),        # 去掉第一个 token
    )

    if step == 0:
        print(f"\n=== 训练前 (step 0)  loss = {loss.item():.3f} ===")
        show_predictions(logits)
        print()

    opt.zero_grad()
    loss.backward()      # 算梯度：每个参数该往哪个方向改
    opt.step()           # 更新参数

    if step % 20 == 0:
        print(f"step {step:3d}  loss = {loss.item():.3f}")

print("\n=== 训练后 (step 100) ===")
show_predictions(logits)