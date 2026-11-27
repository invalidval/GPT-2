"""手写 attention vs SDPA 训练基准:同数据、同配置,只换 attention 实现。

测三个维度:
  1. 吞吐(token/s)      — 训练速度
  2. 峰值显存(GB)        — 资源占用
  3. 随 seq_len 的伸缩    — 手写版 O(S²) vs SDPA(flash) 的差距应随序列变长拉大

用法: python bench_attn.py
"""

import time
import torch

import Model        # 手写 attention
import Model_SDPA   # SDPA 版

CONFIG = dict(nlayers=6, n_ctx=2048, d_model=384, n_head=6,
              vcb_sz=50257, dropout=0.0, scale=True)
SEQ_LENS = [256, 1024, 2048]     # 递增序列长度,看伸缩性
BATCH = 8
WARMUP, TIMED = 3, 10


def bench(build, seq_len, device="cuda"):
    torch.manual_seed(42)
    model = build(**CONFIG).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def step():
        x = torch.randint(0, CONFIG["vcb_sz"], (BATCH, seq_len), device=device)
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


print(f"{'seq_len':>8} | {'手写 tok/s':>12} {'GB':>6} | {'SDPA tok/s':>12} {'GB':>6} | {'提速':>6} {'省显存':>7}")
print("-" * 78)
for s in SEQ_LENS:
    t1, m1 = bench(Model.GPT2, s)
    t2, m2 = bench(Model_SDPA.GPT2, s)
    print(f"{s:>8} | {t1:>12,.0f} {m1:>6.2f} | {t2:>12,.0f} {m2:>6.2f} | "
          f"{t2/t1:>5.1f}x {m1/m2:>6.1f}x")
