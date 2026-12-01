"""把多个语料按比例混合,tokenize 后拼成连续的 token 流,存成 train.bin / val.bin。

每个输入的格式是  名字=目录:份额。份额是 token 占比的相对值,9 和 1 就是 9:1。
文档从各个来源交替取出,所以任意一段数据里配比都大致均匀,不会出现整段只有数学
或只有网页的情况。

bin 文件是 uint32 的 token id,文档之间插一个 EOS。训练时按固定长度切片。
开头先取 val-tokens 个 token 做验证集,其余做训练集,两者来自同一份混合数据。

用法(第一批约 10 亿 token,数学占 10%):
    python -m gpt2.prepare_data.prepare_mixture \
        --input web=/workspace/chenyu/code/data/fineweb-clean-10bt:9 \
        --input math=/workspace/chenyu/code/data/finemath-clean-4plus:1 \
        --max-tokens 1e9 --val-tokens 5e6 \
        --out-dir /workspace/chenyu/code/data/bin-smoke
"""
import argparse
import glob
import json
import os
import random

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

TOKENIZER = "Qwen/Qwen2.5-1.5B"       # 与 configs 里的 vcb_sz / eos_id 对应
SEED = 42
BATCH_DOCS = 1000        # 每攒够这么多文档 tokenize 一次(开头几批更小,见 batch_size)
FLUSH_BYTES = 64 << 20   # 每攒够 64MB 写一次盘
REPORT_EVERY = 200_000_000
DEFAULT_RATE = 0.25       # 还没有统计数据时,先按每 4 个字符 1 个 token 估计
DEFAULT_LEN = 500         # 还没有统计数据时,先按每篇 500 个 token 估计


class Source:
    """一个语料来源:按文件顺序流式读出文档,并记录已经用掉的 token 数。"""

    def __init__(self, name, path, share):
        self.name, self.share = name, share
        self.files = sorted(glob.glob(os.path.join(path, "*.parquet")))
        if not self.files:
            raise SystemExit(f"{name}: {path} 下没有 parquet 文件")
        random.Random(SEED).shuffle(self.files)
        self.docs = self._iter_docs()
        self.tokens = 0      # 已经分词的 token 数(含 EOS)
        self.chars = 0       # 已经分词的字符数
        self.n_docs = 0      # 已经分词的文档数
        self.pending = 0     # 已经取出、还没分词的文档的字符数
        self.done = False

    def _iter_docs(self):
        for f in self.files:
            for batch in pq.ParquetFile(f).iter_batches(batch_size=500, columns=["text"]):
                yield from batch.column("text").to_pylist()

    def next_doc(self):
        doc = next(self.docs, None)
        if doc is None:
            self.done = True
        return doc

    def est_tokens(self):
        """已有的 token 数,加上已取出但还没分词的文档的估计值。"""
        rate = self.tokens / self.chars if self.chars else DEFAULT_RATE
        return self.tokens + self.pending * rate

    def doc_len(self):
        """平均每篇多少 token。"""
        return self.tokens / self.n_docs if self.n_docs else DEFAULT_LEN


def parse_input(spec):
    """'名字=目录:份额' -> (名字, 目录, 份额)"""
    left, _, share = spec.rpartition(":")
    name, _, path = left.partition("=")
    try:
        share = float(share)
    except ValueError:
        share = 0.0
    if not (name and path and share > 0):
        raise SystemExit(f"--input 的格式应为 名字=目录:份额,收到的是 {spec}")
    return name, path, share


def pick_source(sources, rng):
    """选下一个取文档的来源,让各来源的 token 占比趋近各自的份额,并且在整条数据里均匀散布。

    每个来源的"缺口" = 按份额应得的 token 数 - 已有的 token 数(含还没分词的估计值),
    再除以这个来源每篇的平均长度,换算成"还差几篇"。除以平均长度是关键:
    否则长文档的来源会被取得偏多,按篇数是 9:1,按 token 就不是了。
    取"还差篇数"最大的那个来源。加上一个 0 到 1 篇之间的随机量,取用顺序就是随机的,
    同时任何来源最多只会超出份额不到一篇的量,不会出现连续多篇同一来源的成簇现象。
    """
    active = [s for s in sources if not s.done]
    if not active:
        return None
    est = [s.est_tokens() for s in sources]
    share_sum = sum(s.share for s in sources)
    total = sum(est)
    gap = {id(s): s.share / share_sum * total - e for s, e in zip(sources, est)}
    return max(active, key=lambda s: gap[id(s)] / s.doc_len() + rng.random())


class BinWriter:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.buf = bytearray()
        self.tokens = 0
        self.docs = 0

    def write(self, ids):
        self.buf += np.array(ids, dtype=np.uint32).tobytes()
        if len(self.buf) >= FLUSH_BYTES:
            self.flush()

    def flush(self):
        self.f.write(self.buf)
        self.buf.clear()

    def close(self):
        self.flush()
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", required=True,
                    help="名字=目录:份额,可以传多次。份额是 token 占比的相对值")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=float, default=0,
                    help="训练集取够多少 token 就停;0 表示把输入全部处理完")
    ap.add_argument("--val-tokens", type=float, default=5e6)
    ap.add_argument("--tokenizer", default=TOKENIZER)
    args = ap.parse_args()

    sources = [Source(*parse_input(spec)) for spec in args.input]
    for s in sources:
        print(f"{s.name}: {len(s.files)} 个文件,份额 {s.share}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    tok.model_max_length = 2 ** 31     # 不截断,也不打印"超过最大长度"的警告
    eos = tok.eos_token_id
    os.makedirs(args.out_dir, exist_ok=True)

    val_max, train_max = int(args.val_tokens), int(args.max_tokens)
    writers = {"val": BinWriter(os.path.join(args.out_dir, "val.bin")),
               "train": BinWriter(os.path.join(args.out_dir, "train.bin"))}
    phase = "val" if val_max > 0 else "train"
    rng = random.Random(SEED)
    pending, owners = [], []          # 攒起来一起 tokenize 的文档,以及各自属于哪个来源
    n_batches = 0

    def batch_size():
        """开头几批很小(25 篇起,逐批翻倍),尽快学到各来源"每个字符多少 token";
        之后放大到 BATCH_DOCS。否则第一批 1000 篇全靠预设值估计,配比会偏。"""
        return min(BATCH_DOCS, 25 * 2 ** n_batches)

    def emit():
        nonlocal phase, n_batches
        encoded = tok(pending, add_special_tokens=False)["input_ids"]
        for ids, s, text in zip(encoded, owners, pending):
            if phase == "val" and writers["val"].tokens >= val_max:
                phase = "train"
            ids = ids + [eos]
            writers[phase].write(ids)
            writers[phase].tokens += len(ids)
            writers[phase].docs += 1
            s.tokens += len(ids)
            s.chars += len(text)         # 之后用它估计"已取出、还没分词"的文档有多少 token
            s.n_docs += 1
            s.pending -= len(text)
        pending.clear()
        owners.clear()
        n_batches += 1

    last_report = 0
    while not (phase == "train" and train_max and writers["train"].tokens >= train_max):
        s = pick_source(sources, rng)
        if s is None:
            break
        doc = s.next_doc()
        if doc is None:
            print(f"[warn] {s.name} 已经用完,之后的配比只在剩下的来源之间分配", flush=True)
            continue
        if not doc.strip():
            continue
        pending.append(doc)
        owners.append(s)
        s.pending += len(doc)
        if len(pending) >= batch_size():
            emit()
            total = sum(x.tokens for x in sources)
            if total - last_report >= REPORT_EVERY:
                last_report = total
                report(sources, total, writers)

    if pending:
        emit()
    for w in writers.values():
        w.close()
    report(sources, sum(x.tokens for x in sources), writers)

    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump({"tokenizer": args.tokenizer, "eos_id": eos,
                   "train_tokens": writers["train"].tokens, "val_tokens": writers["val"].tokens,
                   "sources": [{"name": s.name, "files": len(s.files), "exhausted": s.done,
                                "tokens": s.tokens} for s in sources]},
                  f, indent=2, ensure_ascii=False)


def fmt(n):
    """token 数的人话写法:1234 -> '1234',2.5e6 -> '2.5M',1.2e9 -> '1.20B'"""
    if n < 1e6:
        return str(n)
    return f"{n / 1e6:.1f}M" if n < 1e9 else f"{n / 1e9:.2f}B"


def report(sources, total, writers):
    print(f"已处理 {fmt(total)} token | " + " | ".join(
        f"{s.name} {fmt(s.tokens)} ({s.tokens / max(1, total) * 100:.1f}%"
        f"{',已用完' if s.done else ''})" for s in sources), flush=True)
    print(f"  训练集 {fmt(writers['train'].tokens)} token,"
          f"验证集 {fmt(writers['val'].tokens)} token", flush=True)


if __name__ == "__main__":
    main()
