"""混合打包:fineweb(去污后) + finemath 系语料按比例混合,输出 train/val .bin。

与 prepare_data.py 的区别:
    - 支持多个输入目录,每个可指定重复遍数(上采样)
    - 数学语料(finemath-4plus / infiwebmath-4plus)官方已去污,直接混入
    - 文档级交错 shuffle,保证每个局部窗口内配比均匀

配方(约 350B token @ 10% math):
    python scripts/prepare_mixture.py \
        --input data/fineweb-clean/CC-MAIN-2023-50:1 \
        --input data/fineweb-clean/CC-MAIN-2024-10:1 \
        --input <云存储>/finemath/finemath-4plus:2 \
        --input <云存储>/finemath/infiwebmath-4plus:2 \
        --out-dir data/bin --seq-len 4096 --val-tokens 5000000

124M 冒烟(小规模):
    python scripts/prepare_mixture.py \
        --input data/fineweb-clean/10BT:1 \
        --input <云存储>/finemath/finemath-4plus:0.3 \
        --out-dir data/bin-smoke --seq-len 1024

说明: 重复遍数可以是小数(0.3 = 随机抽 30% 文档);同一文档重复混入
相当于上采样,FineMath 官方实验表明数学内容重复混入无害甚至有益。
"""
import argparse
import glob
import os
import random

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from tqdm import tqdm

TOKENIZER = "Qwen/Qwen2.5-1.5B"
SEED = 42


def iter_docs(path):
    t = pq.read_table(path, columns=["text"])
    return t.column("text").to_pylist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", required=True,
                    help="格式 目录:重复遍数,可多次传入")
    ap.add_argument("--out-dir", default="data/bin")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--val-tokens", type=int, default=5_000_000)
    ap.add_argument("--num-proc", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    sep_id = tok.eos_token_id
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. 收集 (parquet路径, 重复遍数) 并按 seed 打散
    rng = random.Random(SEED)
    plan = []  # [(path, epochs)]
    for spec in args.input:
        d, _, ep = spec.rpartition(":")
        ep = float(ep)
        files = sorted(glob.glob(os.path.join(d, "*.parquet")))
        assert files, f"no parquet under {d}"
        whole = int(ep)
        frac = ep - whole
        for _ in range(whole):
            plan += [(f, 1.0) for f in files]
        if frac > 0:
            # 小数部分:随机抽 frac 比例的文件,各算一遍
            k = max(1, int(len(files) * frac))
            plan += [(f, 1.0) for f in rng.sample(files, k)]
        print(f"{d}: {len(files)} files x {ep} epochs")
    rng.shuffle(plan)

    # 2. 流式 tokenize + 拼接写 bin;val 从头部切出
    train_f = open(os.path.join(args.out_dir, "train.bin"), "wb")
    val_f = open(os.path.join(args.out_dir, "val.bin"), "wb")
    n_train = n_val = 0
    val_done = False

    for path, _ in tqdm(plan, desc="files"):
        docs = iter_docs(path)
        rng.shuffle(docs)  # 文档级打散(数学与通用在各文件内天然分离)
        batch, BATCH = [], 1000
        for text in tqdm(docs, desc="docs", leave=False):
            batch.append(text)
            if len(batch) == BATCH:
                ids_list = tok(batch, add_special_tokens=False)["input_ids"]
                for ids in ids_list:
                    arr = np.array(ids + [sep_id], dtype=np.uint32)
                    if not val_done:
                        val_f.write(arr.tobytes())
                        n_val += len(arr)
                        if n_val >= args.val_tokens:
                            val_done = True
                        continue
                    train_f.write(arr.tobytes())
                    n_train += len(arr)
                batch = []
        if batch:  # 尾批
            ids_list = tok(batch, add_special_tokens=False)["input_ids"]
            for ids in ids_list:
                arr = np.array(ids + [sep_id], dtype=np.uint32)
                if not val_done:
                    val_f.write(arr.tobytes())
                    n_val += len(arr)
                    if n_val >= args.val_tokens:
                        val_done = True
                    continue
                train_f.write(arr.tobytes())
                n_train += len(arr)

    train_f.close()
    val_f.close()
    print(f"train tokens: {n_train/1e9:.2f}B -> {args.out_dir}/train.bin")
    print(f"val   tokens: {n_val/1e6:.2f}M -> {args.out_dir}/val.bin")
    print(f"seq_len {args.seq_len}: ~{n_train // args.seq_len} 个训练样本")


if __name__ == "__main__":
    main()
