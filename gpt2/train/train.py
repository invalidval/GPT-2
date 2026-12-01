'''
数据并行，程序会为每个GPU创建一个进程，每个进程中有对应的模型和优化器本地副本，并且每个优化器上不仅模型参数相同（有相关的扩展优化技术对模型参数进行分片，如FSDP，后面会进行介绍），
优化器的随机数种子也相同。DDP会在训练过程内部维持这种同步。每个不同的进程中会接受到不同的数据集样本采样（即Data Parallel，数据并行）。
'''

import torch
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import Dataset, DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP

import torch.distributed as dist
from torch.distributed import init_process_group, destroy_process_group
import os
import math
import sys

import argparse, json

from gpt2.model import GPT2Handwritten as GPT2  # 手写模型

from contextlib import nullcontext
from functools import partial

import re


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

    init_process_group(backend = "nccl", rank = rank, world_size = world_size)

    print(f"[rank {rank}] process group ready", flush=True)


def prepare_dataloader(dataset, batch_size):
    return DataLoader(
        dataset,
        batch_size = batch_size,
        pin_memory = True,
        shuffle = False,
        sampler = DistributedSampler(dataset),
        drop_last = True,
    )

def calc_grad_accum(batch_tokens, micro_batch, seq_len, world_size):
    per_micro = micro_batch * seq_len * world_size
    accum = max(1, (batch_tokens + per_micro // 2) // per_micro)
    if accum * per_micro == batch_tokens:
        return accum
    else: sys.exit(1)

def prune_checkpoints(path, keep_last):
    """GLM: 只保留步数最大的 keep_last 个 checkpoint,其余删除。keep_last <= 0 表示全部保留。"""
    if keep_last <= 0:
        return
    steps = sorted(int(m.group(1)) for f in os.listdir(path)
                   if (m := re.fullmatch(r"checkpoint_(\d+)\.pt", f)))
    for s in steps[:-keep_last]:
        os.remove(os.path.join(path, f"checkpoint_{s}.pt"))

class Trainer:
    def __init__(self, model, train_data, optimizer, gpu_id, save_every, dtype="float32"):
        self.gpu_id = gpu_id
        self.model = model.to(gpu_id)
        self.train_data = train_data
        self.optimizer  = optimizer
        self.save_every = save_every

        self.model = DDP(model, device_ids = [gpu_id]) # 将模型封装进GPU
        if dtype == "bfloat16":
            self.autocast = partial(torch.autocast, "cuda", dtype=torch.bfloat16)
        elif dtype == "float32":
            self.autocast = nullcontext       # 不开混合精度,行为和现在一样
        else:
            raise ValueError(f"不支持的 dtype: {dtype}")
    
    def _save_checkpoint(self, step, epoch, path, keep_last = 3):
        os.makedirs(path, exist_ok=True)
        ckp = {
            "model": self.model.module.state_dict(), # 模型 当前的参数状态
            "optimizer": self.optimizer.state_dict(),
            "step": step,
            "epoch": epoch,
        
        }
        PATH = os.path.join(path, f"checkpoint_{step}.pt")
        torch.save(ckp, PATH)
        print(f"Step {step} | checkpoint saved at {PATH}", flush = True)
        prune_checkpoints(path, keep_last)

    def _load_checkpoint(self, path):
        ckp = torch.load(path, map_location = "cpu")

        self.model.module.load_state_dict(ckp["model"])
        self.optimizer.load_state_dict(ckp["optimizer"])
        for state in self.optimizer.state.values():
            for k,v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(self.gpu_id)
        st = next(iter(self.optimizer.state.values()))
        print(f"[rank {self.gpu_id}] exp_avg on {st['exp_avg'].device}", flush=True)

        print(f"[rank {self.gpu_id}] resumed from {path} "
              f"(step {ckp['step']}, epoch {ckp['epoch']})", flush=True)
        return ckp["step"], ckp["epoch"]
        
    
    def _micro_step(self, x, sync):
        x = x.to(self.gpu_id, non_blocking= True)
        with self.autocast():
            output = self.model(x, labels = x)
            loss = output[0]
        loss = loss / self.grad_accum

        if sync:
            loss.backward()
        else:
            with self.model.no_sync():
                loss.backword()

        return loss.detach()

    def _iter_batches(self, start_epoch = 0):
        epoch = start_epoch
        while True:
            self.train_data.sampler.set_epoch(epoch)
            for batch in self.train_data:
                yield batch
            self.epoch = epoch + 1
            epoch += 1
    
    def train(self, max_steps, peak_lr = 6e-4, warmup = 200, resume = None, save_ckpt_path = "ckpt", grad_accum = 1, keep_last = 3):
        self.model.train()
        self.grad_accum = grad_accum
        self.epoch = 0
        step = 0
        if resume:
            step, self.epoch = self._load_checkpoint(resume)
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

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none = True)

            if self.gpu_id == 0 and step % 50 == 0:
                print(f"step {step:5d} | loss {loss.item():.4f} | lr {lr:.2e}")

            if self.gpu_id == 0 and step % self.save_every == 0:
                self._save_checkpoint(step, self.epoch, save_ckpt_path, keep_last)
            step += 1

def main():


    ap = argparse.ArgumentParser()

    ap.add_argument("--config", default = default_config )
    ap.add_argument("--save-ckpt-path", default = default_ckpt_save,
                help="checkpoint 保存路径, 在项目的ckpt/")
    ap.add_argument("--resume", default = None,
                help="checkpoint 路径,如 checkpoint_1000.pt")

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

    dataset = RandomTokenDataset(n_samples=10_000, seq_len=seq_len, vocab=cfg["vcb_sz"])

    loader = prepare_dataloader(dataset, batch_size = micro_batch)    

    optimizer = torch.optim.AdamW(model.parameters(), lr = t["max_lr"],
    weight_decay=t["weight_decay"],
    betas = (t["beta1"], t["beta2"]))

    if local_rank == 0:
        tokens_per_step = micro_batch * seq_len * world_size * grad_accum
        print(f"每步 {micro_batch} × {seq_len} × {world_size} 卡 × 累积 {grad_accum} = "
              f"{tokens_per_step} token;共 {t['total_steps']} 步 = "
              f"{tokens_per_step * t['total_steps'] / 1e9:.2f}B token", flush=True)

    trainer = Trainer(model, loader, optimizer, local_rank,
                      save_every = t.get("save_every", 500),
                      dtype = t.get("dtype", "float32"))

    trainer.train(max_steps = t["total_steps"], peak_lr = t["max_lr"] ,
                  warmup = t["warmup_steps"], resume = args.resume,
                  save_ckpt_path = args.save_ckpt_path,
                  grad_accum = grad_accum, keep_last = t.get("keep_last", 3))
    

    destroy_process_group()
    

if __name__ == "__main__": main()


