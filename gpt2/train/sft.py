'''
SFT(指令微调)训练脚本,由 train.py 改来。区别只有四处,都在注释里标了 "SFT":
1. 数据:SFTDataset 读 prepare_sft 的产物(token + mask 两路对齐的流),
   样本之间不打包,batch 内右侧 pad 到最长;
2. loss:只有 mask=1(assistant 回答)的位置算 loss,其余 label=-100;
3. batch 按条数计(micro_batch × grad_accum × 卡数),不再按 token 数
   —— 每条样本长度不同,token 数本来就不是常数;
4. --init-from:从预训练 checkpoint 只加载模型权重;
   优化器、步数、学习率日程全部重来(--resume 才是断点续训)。

用法(2 卡):
    torchrun --nproc_per_node=2 -m gpt2.train.sft \
        --config gpt2/configs/sft-1p7b.json \
        --sft-dir /workspace/chenyu/code/data/sft-metamath \
        --init-from /workspace/chenyu/code/ckpts/1p7b/checkpoint_64999.pt \
        --save-ckpt-path /workspace/chenyu/code/ckpts/1p7b-sft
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

default_config    = os.path.join(PKG, "configs", "sft-1p7b.json")
default_ckpt_save = os.path.join(REPO, "..", "ckpts")

PAD_ID = 151643        # 右侧 pad 用哪个 token 无所谓(label 是 -100,位置又在 causal 的"未来"),拿 eos 顶上


class SFTDataset(Dataset):
    """prepare_sft 的输出,三个文件共享一个 prefix(如 .../sft):
       sft.bin(uint32 token 流)、sft.mask.bin(uint8,1=算 loss)、sft.len.bin(int32,每条长度)。"""

    def __init__(self, prefix):
        self.tokens  = np.memmap(prefix + ".bin", dtype=np.uint32, mode="r")
        self.mask    = np.memmap(prefix + ".mask.bin", dtype=np.uint8, mode="r")
        lens         = np.fromfile(prefix + ".len.bin", dtype=np.int32)
        self.offsets = np.concatenate([[0], np.cumsum(lens, dtype=np.int64)])

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        s, e = int(self.offsets[i]), int(self.offsets[i + 1])
        ids  = torch.from_numpy(np.array(self.tokens[s:e], dtype=np.int64))
        mask = torch.from_numpy(np.array(self.mask[s:e],   dtype=np.uint8))
        return ids, mask


def collate_sft(batch):
    """一个 batch 右侧 pad 到最长。
    label 规则:mask=1 的位置 = 原 token(算 loss),其余 = -100(不算 loss)。
    pad 在右侧,causal attention 下任何算 loss 的位置都看不到它,所以不用 attention mask。"""
    L = max(len(ids) for ids, _ in batch)
    x = torch.full((len(batch), L), PAD_ID, dtype=torch.int64)
    y = torch.full((len(batch), L), -100,     dtype=torch.int64)
    for i, (ids, m) in enumerate(batch):
        x[i, :len(ids)] = ids
        y[i, :len(ids)] = torch.where(m.bool(), ids, -100)
    return x, y

def get_lr(step, warmup_steps, total_steps, peak_lr):
    if step < warmup_steps:
        return peak_lr * step / max(1, warmup_steps)
    t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    decay = 0.5 * (1 + math.cos(math.pi * t))          # 1 → 0
    return peak_lr * (0.1 + 0.9 * decay)               # 最低衰减到 10% 峰值

def ddp_setup(rank, world_size):
    torch.cuda.set_device(rank)
    init_process_group(backend = "nccl", rank = rank, world_size = world_size)
    print(f"[rank {rank}] process group ready", flush=True)


def prepare_dataloader(dataset, batch_size, shuffle = True, num_workers = 0, collate_fn = None):
    return DataLoader(
        dataset,
        batch_size = batch_size,
        num_workers = num_workers,
        pin_memory = True,
        shuffle = False,                            # 洗牌交给 sampler
        sampler = DistributedSampler(dataset, shuffle = shuffle),
        drop_last = True,
        collate_fn = collate_sft if collate_fn is None else collate_fn,
    )

def prune_checkpoints(path, keep_last):
    """只保留步数最大的 keep_last 个 checkpoint,其余删除。keep_last <= 0 表示全部保留。"""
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
        mp_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
        )
    elif dtype == "float32":
        mp_policy = None
    else:
        raise ValueError(f"不支持的 dtype: {dtype}")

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
        sync_module_states=True,
        use_orig_params=True,
        limit_all_gathers=True,
    )

class Trainer:
    def __init__(self, model, train_data, optimizer, gpu_id, save_every, val_data = None, writer = None):
        self.gpu_id = gpu_id
        self.model = model
        self.train_data = train_data
        self.val_data = val_data
        self.writer = writer
        self.optimizer  = optimizer
        self.save_every = save_every

    def _init_from(self, path):
        """SFT 起点:只加载预训练的模型权重,优化器/步数/学习率日程全部重来。"""
        ckp = torch.load(path, map_location="cpu")
        with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT):
            self.model.load_state_dict(ckp["model"])
        print(f"[rank {self.gpu_id}] model weights loaded from {path} (step {ckp.get('step')})", flush=True)

    def _save_checkpoint(self, step, epoch, path, keep_last = 3):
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
        return ckp["step"], ckp["epoch"]


    def _micro_step(self, x, y, sync):
        x = x.to(self.gpu_id, non_blocking= True)
        y = y.to(self.gpu_id, non_blocking= True)
        # FSDP 的 no_sync() 必须同时包住 forward 和 backward
        ctx = nullcontext() if sync else self.model.no_sync()
        with ctx:
            output = self.model(x, labels = y)      # SFT: labels 不再是 x,提问/pad 位置是 -100
            loss = output[0] / self.grad_accum
            loss.backward()

        return loss.detach()

    @torch.no_grad()
    def _val_loss(self):
        """验证集上的平均 loss。每张卡算自己分到的那部分,再对所有卡求平均。"""
        self.model.eval()
        total, n = 0.0, 0
        for x, y in self.val_data:
            x = x.to(self.gpu_id, non_blocking=True)
            y = y.to(self.gpu_id, non_blocking=True)
            total += self.model(x, labels=y)[0].item()
            n += 1
        avg = torch.tensor(total / max(1, n), device=self.gpu_id)
        dist.all_reduce(avg)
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

    def train(self, max_steps, peak_lr = 2e-5, warmup = 150, resume = None, save_ckpt_path = "ckpt", grad_accum = 1, keep_last = 3, val_every = 500,
            grad_clip = 1.0):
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

            loss = None
            for micro in range(grad_accum):
                x, y = next(batches)               # SFT: batch 是 (token, label) 两个张量
                l = self._micro_step(x, y, sync = (micro == grad_accum - 1))
                loss = l if loss is None else loss + l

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
                self.writer.add_scalar("train/loss", loss.item(), step)
                self.writer.add_scalar("train/lr", lr, step)
                self.writer.add_scalar("train/grad_norm", float(grad_norm), step)
                self.writer.add_scalar("train/peak_mem_gb", torch.cuda.max_memory_allocated() / 1e9, step)

            if step and step % self.save_every == 0 or step + 1 == max_steps:
                self._save_checkpoint(step, self.epoch, save_ckpt_path, keep_last)
            step += 1

        if self.writer is not None:
            self.writer.close()

def main():

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default = default_config)
    ap.add_argument("--sft-dir", required = True,
                help="prepare_sft 的输出目录(里面有 sft.bin / sft.mask.bin / sft.len.bin)")
    ap.add_argument("--init-from", default = None,
                help="预训练 checkpoint 路径;只加载模型权重,训练日程从头开始")
    ap.add_argument("--save-ckpt-path", default = default_ckpt_save,
                help="checkpoint 保存路径")
    ap.add_argument("--resume", default = None,
                help="SFT 自己的 checkpoint 路径,断点续训(恢复优化器和步数)")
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
    micro_batch = t.get("micro_batch", 16)
    grad_accum  = t.get("grad_accum", 8)           # SFT: 按条数组 batch,不再有 batch_tokens 的整除约束

    dataset    = SFTDataset(os.path.join(args.sft_dir, "sft"))
    val_dataset = SFTDataset(os.path.join(args.sft_dir, "sft-val"))
    loader      = prepare_dataloader(dataset, micro_batch, num_workers = 2)
    val_loader  = prepare_dataloader(val_dataset, micro_batch, shuffle = False)

    if local_rank == 0:
        with open(os.path.join(args.sft_dir, "meta.json")) as f:
            meta = json.load(f)
        global_batch = micro_batch * world_size * grad_accum
        print(f"样本 {len(dataset)} 条(meta: {meta});每步 {micro_batch} × {world_size} 卡 × 累积 {grad_accum} "
              f"= {global_batch} 条/步,约 {len(dataset) // global_batch} 步/epoch;"
              f"共 {t['total_steps']} 步 ≈ {t['total_steps'] * global_batch / len(dataset):.1f} epoch", flush=True)

    strategy_name = t.get("sharding_strategy", "shard_grad_op")
    model = wrap_fsdp(model, local_rank, dtype=t.get("dtype", "float32"), strategy_name=strategy_name)

    optimizer = torch.optim.AdamW(model.parameters(), lr = t["max_lr"],
                                  weight_decay = t["weight_decay"],
                                  betas = (t["beta1"], t["beta2"]))

    writer = None
    if local_rank == 0:
        writer = SummaryWriter(log_dir = os.path.join(args.tb_dir or os.path.join(args.save_ckpt_path, "tb"),
                                                      time.strftime("%m%d-%H%M%S")))
        print(f"TensorBoard 日志: {writer.log_dir}", flush=True)

    trainer = Trainer(model, loader, optimizer, local_rank,
                      save_every = t.get("save_every", 1000),
                      val_data = val_loader,
                      writer = writer)

    if args.init_from:
        trainer._init_from(args.init_from)

    trainer.train(max_steps = t["total_steps"], peak_lr = t["max_lr"],
                  warmup = t["warmup_steps"], resume = args.resume,
                  save_ckpt_path = args.save_ckpt_path,
                  grad_accum = grad_accum, keep_last = t.get("keep_last", 2),
                  val_every = t.get("val_every", 250),
                  grad_clip = t.get("grad_clip", 1.0))

    destroy_process_group()


if __name__ == "__main__": main()
