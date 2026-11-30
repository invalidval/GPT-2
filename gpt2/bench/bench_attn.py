"""手写 attention vs SDPA 训练基准:同数据、同配置,只换 attention 实现。

测三个维度:
  1. 吞吐(token/s)      — 训练速度
  2. 峰值显存(GB)        — 资源占用
  3. 随 seq_len 的伸缩    — 手写版 O(S²) vs SDPA(flash) 的差距应随序列变长拉大

输出: 终端表格 + bench_results.png(吞吐/显存随序列长度的伸缩曲线)

用法: python -m gpt2.bench.bench_attn
"""

import time
import torch

import matplotlib
matplotlib.use("Agg")               # 服务器无显示器,强制离线渲染
import matplotlib.pyplot as plt

from gpt2.model import hand_written as hw    # 手写 attention
from gpt2.model import sdpa as sdpa_impl     # SDPA 版

CONFIG = dict(nlayers=6, n_ctx=2048, d_model=384, n_head=6,
              vcb_sz=50257, dropout=0.0, scale=True)
SEQ_LENS = [256, 1024, 2048]     # 递增序列长度,看伸缩性
BATCH = 8
WARMUP, TIMED = 3, 10
OUT = "bench_results.png"


def bench(build, seq_len, device="cuda"):
    torch.manual_seed(42)
    model = build(**CONFIG).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def step():
        x = torch.randint(0, CONFIG["vcb_sz"], (BATCH, seq_len), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, labels=x)[0]
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    for _ in range(WARMUP):          # 预热:编译/cudnn autotune 稳定后再计时
        step()

    torch.cuda.reset_peak_memory_stats()   # 只统计计时段的峰值
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(TIMED):
        step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / TIMED

    mem = torch.cuda.max_memory_allocated() / 1e9
    tps = BATCH * seq_len / dt
    del model, opt
    torch.cuda.empty_cache()
    return tps, mem


# ---------------- 跑基准,收集数据 ----------------
rows = []
print(f"{'seq_len':>8} | {'hw  tok/s':>12} {'GB':>6} | {'SDPA tok/s':>12} {'GB':>6} | {'speedup':>7} {'mem':>5}")
print("-" * 78)
for s in SEQ_LENS:
    t1, m1 = bench(hw.GPT2, s)
    t2, m2 = bench(sdpa_impl.GPT2, s)
    rows.append((s, t1, m1, t2, m2))
    print(f"{s:>8} | {t1:>12,.0f} {m1:>6.2f} | {t2:>12,.0f} {m2:>6.2f} | "
          f"{t2/t1:>6.1f}x {m1/m2:>4.1f}x")

# ---------------- 画图 ----------------
seqs   = [r[0] for r in rows]
hw_tps = [r[1] / 1e3 for r in rows]          # 千 token/s
hw_mem = [r[2] for r in rows]
sd_tps = [r[3] / 1e3 for r in rows]
sd_mem = [r[4] for r in rows]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

ax1.plot(seqs, hw_tps, "o-", label="handwritten")
ax1.plot(seqs, sd_tps, "s-", label="SDPA")
ax1.set_xscale("log", base=2)
ax1.set_yscale("log")
ax1.set_xticks(seqs)
ax1.set_xticklabels([str(s) for s in seqs])
ax1.set_xlabel("seq_len")
ax1.set_ylabel("throughput (k tokens/s)")
ax1.set_title("Throughput: SDPA gap widens with seq_len")
for s, a, b in zip(seqs, hw_tps, sd_tps):
    ax1.annotate(f"{b/a:.1f}x", (s, (a * b) ** 0.5),
                 ha="center", fontsize=9, color="gray")
ax1.legend()
ax1.grid(alpha=0.3)

ax2.plot(seqs, hw_mem, "o-", label="handwritten")
ax2.plot(seqs, sd_mem, "s-", label="SDPA")
ax2.set_xticks(seqs)
ax2.set_xticklabels([str(s) for s in seqs])
ax2.set_xlabel("seq_len")
ax2.set_ylabel("peak memory (GB)")
ax2.set_title("Peak memory: O(S^2) vs ~O(S)")
for x, y in zip(seqs, hw_mem):
    ax2.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                 xytext=(0, 6), ha="center", fontsize=9)
for x, y in zip(seqs, sd_mem):
    ax2.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                 xytext=(0, 6), ha="center", fontsize=9)
ax2.legend()
ax2.grid(alpha=0.3)

fig.suptitle("handwritten attention vs SDPA  "
             f"({CONFIG['nlayers']}L × d{CONFIG['d_model']}, batch {BATCH} × seq, H100)")
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(f"\nsaved: {OUT}")
