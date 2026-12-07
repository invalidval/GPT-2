'''
FSDP（Fully Sharded Data Parallel）数据并行训练脚本：
默认使用 SHARD_GRAD_OP（等价 ZeRO-2，切分优化器状态和梯度，权重不切分，通信量与 DDP 相同）；
也可在 config 的 train.sharding_strategy 中切换为 full_shard（ZeRO-3）或 no_shard（DDP）。
'''

import torch
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import Dataset, DataLoader

import torch.distributed as dist
from torch.distributed import init_process_group, destroy_process_group
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    MixedPrecision,
    StateDictType,
    FullStateDictConfig,
    FullOptimStateDictConfig,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.tensorboard import SummaryWriter

import os
import math
import re
import sys
import time
import logging
import numpy as np

# 屏蔽 PyTorch 2.2 FSDP 保存优化器状态时逐层刷屏的 CUDA Memory Summary 警告
logging.getLogger("torch.distributed.fsdp._optim_utils").setLevel(logging.ERROR)

import argparse, json

from gpt2.model import GPT2SDPARoPE as GPT2  # flash attention + rope

from contextlib import nullcontext
from functools import partial




PKG  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # = handmake/gpt2/
REPO = os.path.dirname(PKG)                                           # = handmake/

default_config    = os.path.join(PKG, "configs", "gpt2-400m.json")    # 小文件,留在项目里
default_ckpt_save = os.path.join(REPO, "..", "ckpts")                 # = /workspace/chenyu/code/ckpts(项目外)

class RandomTokenDataset(Dataset):
    """GLM: 假数据:随机 token id,只用于验证 DDP 管线。
    之后把 __getitem__ 换成 memmap 读 train.bin 就是正式版。"""

    def __init__(self, n_samples, seq_len, vocab):
        self.seq_len = seq_len
        self.vocab = vocab
        self.n = n_samples

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        # 用 i 做种子:所有进程对同一条样本生成相同内容,sampler 负责分派不重叠
        g = torch.Generator().manual_seed(i)
        return torch.randint(0, self.vocab, (self.seq_len,), generator=g)

class BinDataset(Dataset):
    """真实数据:prepare_mixture 生成的 train.bin / val.bin。

    文件是连续的 token 流(uint32),这里按 seq_len 切成定长样本。
    用 memmap 读取,不会把整个文件读进内存。
    """

    def __init__(self, path, seq_len):
        self.data = np.memmap(path, dtype=np.uint32, mode="r")
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) // self.seq_len     # 末尾不足一条的部分丢弃

    def __getitem__(self, i):
        chunk = self.data[i * self.seq_len:(i + 1) * self.seq_len]
        # np.array 总是拷贝出一份普通的 int64 数组(不带着 memmap 的类型),模型要的是 int64
        return torch.from_numpy(np.array(chunk, dtype=np.int64))

def get_lr(step, warmup_steps, total_steps, peak_lr):
    if step < warmup_steps:
        return peak_lr * step / max(1, warmup_steps)
    t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    decay = 0.5 * (1 + math.cos(math.pi * t))          # 1 → 0
    return peak_lr * (0.1 + 0.9 * decay)               # 最低衰减到 10% 峰值

def ddp_setup(rank, world_size):
    # os.environ["MASTER_ADDR"] = "localhost"

    # os.environ["MASTER_PORT"] = "12355"

    torch.cuda.set_device(rank)
    # torch.cuda.set_per_process_memory_fraction(0.100, rank)  # 80GB × 0.08 ≈ 限制 PyTorch 最多申请 6.4GB

    init_process_group(backend = "nccl", rank = rank, world_size = world_size)

    print(f"[rank {rank}] process group ready", flush=True)


def prepare_dataloader(dataset, batch_size, shuffle = True, num_workers = 0):
    return DataLoader(
        dataset,
        batch_size = batch_size,
        num_workers = num_workers,
        pin_memory = True,
        shuffle = False,                            # 洗牌交给 sampler
        sampler = DistributedSampler(dataset, shuffle = shuffle),
        drop_last = True,
    )

def calc_grad_accum(batch_tokens, micro_batch, seq_len, world_size):
    per_micro = micro_batch * seq_len * world_size
    accum = max(1, (batch_tokens + per_micro // 2) // per_micro)
    if accum * per_micro == batch_tokens:
        return accum
    else:
        raise ValueError(f"梯度累积总数不等于batch的token数: {batch_tokens}")

def prune_checkpoints(path, keep_last):
    """GLM: 只保留步数最大的 keep_last 个 checkpoint,其余删除。keep_last <= 0 表示全部保留。"""
    if keep_last <= 0:
        return
    steps = sorted(int(m.group(1)) for f in os.listdir(path)
                   if (m := re.fullmatch(r"checkpoint_(\d+)\.pt", f)))
    for s in steps[:-keep_last]:
        os.remove(os.path.join(path, f"checkpoint_{s}.pt"))

SHARDING_STRATEGIES = {
    "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,  # ≈ ZeRO-2: 切分优化器状态 + 梯度
    "full_shard":    ShardingStrategy.FULL_SHARD,     # ≈ ZeRO-3: 连权重也按 TransformerBlock 切分
    "no_shard":      ShardingStrategy.NO_SHARD,       # ≈ DDP: 不切分
}

def wrap_fsdp(model, gpu_id, dtype="float32", strategy_name="shard_grad_op"):
    if strategy_name not in SHARDING_STRATEGIES:
        raise ValueError(f"不支持的 sharding_strategy: {strategy_name}")

    if dtype == "bfloat16":
        # param 用 bf16 前向/反向; reduce 用 fp32 保证跨卡归约精度; buffer 用 fp32 保护 RoPE 的 freqs_cis
        mp_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
        )
    elif dtype == "float32":
        mp_policy = None
    else:
        raise ValueError(f"不支持的 dtype: {dtype}")

    # 每个 TransformerBlock 单独作为一个 FSDP 单元; wte 和 out 留在同一个根 FSDP 单元内,保持 weight tying
    auto_wrap_policy = partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={type(model.h[0])},
    )

    return FSDP(
        model,
        sharding_strategy=SHARDING_STRATEGIES[strategy_name],
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mp_policy,
        device_id=gpu_id,
        sync_module_states=True,   # 像 DDP 一样把 rank 0 的初始权重广播给所有卡
        use_orig_params=True,
        limit_all_gathers=True,    # 限制同时在途的 all-gather,削通信缓冲峰值显存
    )

class Trainer:
    def __init__(self, model, train_data, optimizer, gpu_id, save_every, val_data = None, writer = None):
        self.gpu_id = gpu_id
        self.model = model         # 已经由 wrap_fsdp 封装好的 FSDP 模型
        self.train_data = train_data
        self.val_data = val_data
        self.writer = writer
        self.t_last = None
        self.optimizer  = optimizer
        self.save_every = save_every
    
    def _save_checkpoint(self, step, epoch, path, keep_last = 3):
        # FSDP 保存时必须所有 rank 一起进入以聚合分片,只在 rank 0 的 CPU 上落盘
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        optim_policy = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, save_policy, optim_policy):
            model_state = self.model.state_dict()
            optim_state = FSDP.optim_state_dict(self.model, self.optimizer)

        if self.gpu_id == 0:
            os.makedirs(path, exist_ok=True)
            ckp = {
                "model": model_state,
                "optimizer": optim_state,
                "step": step,
                "epoch": epoch,
            }
            PATH = os.path.join(path, f"checkpoint_{step}.pt")
            torch.save(ckp, PATH)
            print(f"Step {step} | checkpoint saved at {PATH}", flush = True)
            prune_checkpoints(path, keep_last)
        dist.barrier()

    def _load_checkpoint(self, path):
        ckp = torch.load(path, map_location = "cpu")
        with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT):
            self.model.load_state_dict(ckp["model"])
            optim_state = FSDP.optim_state_dict_to_load(
                model=self.model,
                optim=self.optimizer,
                optim_state_dict=ckp["optimizer"],
            )
            self.optimizer.load_state_dict(optim_state)

        print(f"[rank {self.gpu_id}] resumed from {path} "
              f"(step {ckp['step']}, epoch {ckp['epoch']})", flush=True)
        st = next(iter(self.optimizer.state.values()))
        print(f"[rank {self.gpu_id}] optim step={float(st['step'])}, exp_avg norm={st['exp_avg'].norm():.4f}")
        return ckp["step"], ckp["epoch"]
        
    
    def _micro_step(self, x, sync):
        x = x.to(self.gpu_id, non_blocking= True)
        # FSDP 的 no_sync() 必须同时包住 forward 和 backward
        ctx = nullcontext() if sync else self.model.no_sync()
        with ctx:
            output = self.model(x, labels = x)
            loss = output[0] / self.grad_accum
            loss.backward()

        return loss.detach()

    @torch.no_grad()
    def _val_loss(self):
        """验证集上的平均 loss。每张卡算自己分到的那部分,再对所有卡求平均。"""
        self.model.eval()
        total, n = 0.0, 0
        for x in self.val_data:
            x = x.to(self.gpu_id, non_blocking=True)
            total += self.model(x, labels=x)[0].item()
            n += 1
        avg = torch.tensor(total / max(1, n), device=self.gpu_id)
        dist.all_reduce(avg)                    # 各卡求和
        self.model.train()
        return avg.item() / dist.get_world_size()

    def _iter_batches(self, start_epoch = 0):
        epoch = start_epoch
        while True:
            self.train_data.sampler.set_epoch(epoch)
            for batch in self.train_data:
                yield batch
            self.epoch = epoch + 1
            epoch += 1
    
    def train(self, max_steps, peak_lr = 6e-4, warmup = 200, resume = None, save_ckpt_path = "ckpt", grad_accum = 1, keep_last = 3, val_every = 500,
            tokens_per_step = 0, grad_clip = 1.0):
        self.model.train()
        self.grad_accum = grad_accum
        self.epoch = 0
        step = 0
        if resume:
            step, self.epoch = self._load_checkpoint(resume)
            self.epoch += 1
            step += 1

        batches = self._iter_batches(self.epoch)

        while step < max_steps:
            lr = get_lr(step, warmup, max_steps, peak_lr)
            for g in self.optimizer.param_groups:
                g["lr"] = lr

            # 一个 step = grad_accum 个 micro-batch,最后一个负责同步梯度
            loss = None
            for micro in range(grad_accum):
                l = self._micro_step(next(batches), sync = (micro == grad_accum - 1))
                loss = l if loss is None else loss + l

            # FSDP 下必须用 model.clip_grad_norm_,才会跨卡统计全局梯度范数
            grad_norm = self.model.clip_grad_norm_(grad_clip)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none = True)

            if self.gpu_id == 0 and step % 50 == 0:
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                print(f"step {step:5d} | loss {loss.item():.4f} | lr {lr:.2e} | peak mem {peak_gb:.2f}GB")

            if self.val_data is not None and step % val_every == 0:
                val = self._val_loss()
                if self.gpu_id == 0:
                    print(f"step {step:5d} | val loss {val:.4f}", flush = True)
                    if self.writer is not None:
                        self.writer.add_scalar("val/loss", val, step)
            
            if self.writer is not None:
                now = time.time()
                self.writer.add_scalar("train/loss", loss.item(), step)       # 这一步所有 micro-batch 的平均
                self.writer.add_scalar("train/lr", lr, step)
                self.writer.add_scalar("train/grad_norm", float(grad_norm), step)   # 裁剪前的梯度范数,长期远小于 1 说明裁剪没起作用
                self.writer.add_scalar("train/peak_mem_gb", torch.cuda.max_memory_allocated() / 1e9, step)
                if self.t_last is not None and tokens_per_step:
                    self.writer.add_scalar("train/tokens_per_sec", tokens_per_step / (now - self.t_last), step)
                self.t_last = now

            if step and step % self.save_every == 0 or step + 1 == max_steps:
                self._save_checkpoint(step, self.epoch, save_ckpt_path, keep_last)
            step += 1

        if self.writer is not None:
            self.writer.close()

def main():


    ap = argparse.ArgumentParser()

    ap.add_argument("--config", default = default_config )
    ap.add_argument("--save-ckpt-path", default = default_ckpt_save,
                help="checkpoint 保存路径, 在项目的ckpt/")
    ap.add_argument("--resume", default = None,
                help="checkpoint 路径,如 checkpoint_1000.pt")
    ap.add_argument("--data-dir", default = None,
                help="prepare_mixture 的输出目录(里面有 train.bin 和 val.bin);不给则用随机 token 假数据")
    ap.add_argument("--tb-dir", default = None,
                help="TensorBoard 日志目录;默认是 checkpoint 目录下的 tb/,每次运行一个子目录")

    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    print(f"[rank {local_rank}] hello, entering main", flush=True)

    ddp_setup(local_rank, world_size)

    model = GPT2(nlayers=cfg["nlayers"], n_ctx=cfg["n_ctx"],
                 d_model=cfg["d_model"], n_head=cfg["n_head"],
                 vcb_sz=cfg["vcb_sz"], dropout=cfg["dropout"],
                 scale=cfg["scale"])

    t = cfg["train"]
    seq_len = t.get("seq_len", cfg["n_ctx"])
    micro_batch = t.get("micro_batch", 8)
    assert seq_len <= cfg["n_ctx"], f"seq_len({seq_len}) 不能超过模型的 n_ctx({cfg['n_ctx']})"
    
    grad_accum = calc_grad_accum(t["batch_tokens"], micro_batch, seq_len, world_size)

    if args.data_dir:
        dataset = BinDataset(os.path.join(args.data_dir, "train.bin"), seq_len)
        val_dataset = BinDataset(os.path.join(args.data_dir, "val.bin"), seq_len)
        # 训练集用两个子进程提前读数据,避免训练时停下来等网络盘
        loader = prepare_dataloader(dataset, micro_batch, num_workers = 2)
        val_loader = prepare_dataloader(val_dataset, micro_batch, shuffle = False)
        if local_rank == 0:
            per_epoch = micro_batch * world_size * grad_accum
            print(f"训练集 {len(dataset) * seq_len / 1e6:.1f}M token,验证集 {len(val_dataset) * seq_len / 1e6:.1f}M token;"
                  f"每轮数据约 {len(dataset) // per_epoch} 步", flush=True)
    else:
        dataset = RandomTokenDataset(n_samples=10_000, seq_len=seq_len, vocab=cfg["vcb_sz"])
        loader = prepare_dataloader(dataset, micro_batch)
        val_loader = None
        if local_rank == 0:
            print("没有指定 --data-dir,使用随机 token 假数据", flush=True)

    # 必须先用 FSDP 封装切分参数,再用分片后的 model.parameters() 创建 optimizer
    strategy_name = t.get("sharding_strategy", "shard_grad_op")
    model = wrap_fsdp(model, local_rank, dtype=t.get("dtype", "float32"), strategy_name=strategy_name)

    optimizer = torch.optim.AdamW(model.parameters(), lr = t["max_lr"],
                                  weight_decay = t["weight_decay"],
                                  betas = (t["beta1"], t["beta2"]))

    tokens_per_step = micro_batch * seq_len * world_size * grad_accum

    # TensorBoard 只在 rank 0 上写;每次运行建一个带时间的子目录,方便把多次运行画在一起对比
    writer = None

    if local_rank == 0:
        writer = SummaryWriter(log_dir = os.path.join(args.tb_dir or os.path.join(args.save_ckpt_path, "tb"),
                                                      time.strftime("%m%d-%H%M%S")))
        print(f"TensorBoard 日志: {writer.log_dir}", flush=True)

    if local_rank == 0:
        print(f"FSDP({strategy_name}) | 每步 {micro_batch} × {seq_len} × {world_size} 卡 × 累积 {grad_accum} = "
              f"{tokens_per_step} token;共 {t['total_steps']} 步 = "
              f"{tokens_per_step * t['total_steps'] / 1e9:.2f}B token", flush=True)

    trainer = Trainer(model, loader, optimizer, local_rank,
                      save_every = t.get("save_every", 500),
                      val_data = val_loader,
                      writer = writer)

    trainer.train(max_steps = t["total_steps"], peak_lr = t["max_lr"] ,
                  warmup = t["warmup_steps"], resume = args.resume,
                  save_ckpt_path = args.save_ckpt_path,
                  grad_accum = grad_accum, keep_last = t.get("keep_last", 3),
                  val_every = t.get("val_every", 500),
                  tokens_per_step = micro_batch * seq_len * world_size * grad_accum,
                  grad_clip = t.get("grad_clip", 1.0))

    destroy_process_group()
    

if __name__ == "__main__": main()


