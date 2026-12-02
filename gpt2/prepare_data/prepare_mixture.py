"""把多个语料按比例混合,tokenize 后拼成连续的 token 流,存成 train.bin / val.bin。

每个输入的格式是  名字=路径:份额。份额是 token 占比的相对值,9 和 1 就是 9:1。
路径可以是两种:
    parquet 目录      读出文本,分词。
    .bin 文件         本脚本之前的输出。按 EOS 切回一篇篇文档,直接用现成的 token,不再分词。
                      适合把已经打包好的数据并进一个新的包里,省掉重新分词的时间。
文档从各个来源交替取出,所以任意一段数据里配比都大致均匀,不会出现整段只有数学
或只有网页的情况。

bin 文件是 uint32 的 token id,文档之间插一个 EOS。训练时按固定长度切片。
开头先取 val-tokens 个 token 做验证集,其余做训练集,两者来自同一份混合数据。

用法(把已有的 8B 并进 34B,其余补网页):
    python -m gpt2.prepare_data.prepare_mixture \
        --input old=/workspace/chenyu/code/data/bin-8b/train.bin:8 \
        --input web=/workspace/chenyu/code/data/fineweb-clean-100bt:26 \
        --max-tokens 34e9 --val-tokens 1e7 \
        --out-dir /workspace/chenyu/code/data/bin-34b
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
CHUNK_TOKENS = 64 << 20   # 读 .bin 时,一次读多少个 token 到内存里找 EOS


class Source:
    """一个语料来源,并记录已经用掉的 token 数。

    path 是 parquet 目录:读出文本,之后分词。
    path 是 .bin 文件:按 EOS 切回一篇篇文档,直接用现成的 token,不再分词。
    """

    def __init__(self, name, path, share, eos):
        self.name, self.share, self.eos = name, share, eos
        self.is_bin = path.endswith(".bin")
        if self.is_bin:
            if not os.path.exists(path):
                raise SystemExit(f"{name}: 找不到 {path}")
            self.data = np.memmap(path, dtype=np.uint32, mode="r")
        else:
            self.files = sorted(glob.glob(os.path.join(path, "*.parquet")))
            if not self.files:
                raise SystemExit(f"{name}: {path} 下没有 parquet 文件")
            random.Random(SEED).shuffle(self.files)
        self.docs = self._iter_docs()
        self.tokens = 0          # 已经写入的 token 数(含 EOS)
        self.chars = 0           # 已经分词的字符数,用来估计还没分词的文档有多少 token
        self.n_docs = 0
        self.pending_chars = 0   # 已取出、还没分词的文档的字符数
        self.pending_tokens = 0  # 已取出、还没写入的 .bin 文档的 token 数(这个是准确的)
        self.done = False

    def describe(self):
        if self.is_bin:
            return f"{len(self.data) / 1e9:.2f}B token"
        return f"{len(self.files)} 个文件"

    def _iter_docs(self):
        if self.is_bin:
            start = 0                          # 当前这篇文档的起点
            for lo in range(0, len(self.data), CHUNK_TOKENS):
                chunk = np.asarray(self.data[lo:lo + CHUNK_TOKENS])
                for end in np.flatnonzero(chunk == self.eos) + lo:
                    yield self.data[start:end]     # 不含 EOS,写入时会重新加上
                    start = end + 1
            if start < len(self.data):
                yield self.data[start:]
            return
        for f in self.files:
            for batch in pq.ParquetFile(f).iter_batches(batch_size=500, columns=["text"]):
                yield from batch.column("text").to_pylist()

    def next_doc(self):
        doc = next(self.docs, None)
        if doc is None:
            self.done = True
        return doc

    def est_tokens(self):
        """已经写入的 token 数,加上已取出但还没写入的文档的估计值(.bin 文档是准确值)。"""
        rate = self.tokens / self.chars if self.chars else DEFAULT_RATE
        return self.tokens + self.pending_chars * rate + self.pending_tokens

    def doc_len(self):
        """平均每篇多少 token。"""
        return self.tokens / self.n_docs if self.n_docs else DEFAULT_LEN


def parse_input(spec):
    """'名字=路径:份额' -> (名字, 路径, 份额)。路径是 parquet 目录或 .bin 文件"""
    left, _, share = spec.rpartition(":")
    name, _, path = left.partition("=")
    try:
        share = float(share)
    except ValueError:
        share = 0.0
    if not (name and path and share > 0):
        raise SystemExit(f"--input 的格式应为 名字=路径:份额,收到的是 {spec}")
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
    def __init__(self, path, eos):
        self.f = open(path, "wb")
        self.buf = bytearray()
        self.eos_bytes = np.uint32(eos).tobytes()
        self.tokens = 0
        self.docs = 0

    def write(self, ids):
        """写一篇文档的 token,并在结尾补一个 EOS。ids 可以是 list 或 numpy 数组。"""
        self.buf += np.asarray(ids, dtype=np.uint32).tobytes()
        self.buf += self.eos_bytes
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
                    help="名字=路径:份额,可以传多次。路径是 parquet 目录或 .bin 文件;份额是 token 占比的相对值")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=float, default=0,
                    help="训练集取够多少 token 就停;0 表示把输入全部处理完")
    ap.add_argument("--val-tokens", type=float, default=5e6)
    ap.add_argument("--tokenizer", default=TOKENIZER)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    tok.model_max_length = 2 ** 31     # 不截断,也不打印"超过最大长度"的警告
    eos = tok.eos_token_id

    # .bin 来源要知道 EOS 是哪个 id 才能切回文档,所以先加载分词器
    sources = [Source(*parse_input(spec), eos) for spec in args.input]
    for s in sources:
        print(f"{s.name}: {s.describe()},份额 {s.share}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)

    val_max, train_max = int(args.val_tokens), int(args.max_tokens)
    writers = {"val": BinWriter(os.path.join(args.out_dir, "val.bin"), eos),
               "train": BinWriter(os.path.join(args.out_dir, "train.bin"), eos)}
    phase = "val" if val_max > 0 else "train"
    rng = random.Random(SEED)
    pending = []                      # 已取出、还没写入的 (来源, 文档)。文档是文本或 token 数组
    n_batches = 0

    def batch_size():
        """开头几批很小(25 篇起,逐批翻倍),尽快学到各来源"每个字符多少 token";
        之后放大到 BATCH_DOCS。否则第一批 1000 篇全靠预设值估计,配比会偏。"""
        return min(BATCH_DOCS, 25 * 2 ** n_batches)

    def emit():
        nonlocal phase, n_batches
        texts = [d for _, d in pending if isinstance(d, str)]
        encoded = iter(tok(texts, add_special_tokens=False)["input_ids"]) if texts else iter(())
        for s, d in pending:
            if phase == "val" and writers["val"].tokens >= val_max:
                phase = "train"
            ids = next(encoded) if isinstance(d, str) else d      # .bin 文档不用分词
            writers[phase].write(ids)
            writers[phase].tokens += len(ids) + 1
            writers[phase].docs += 1
            s.tokens += len(ids) + 1
            s.n_docs += 1
            if isinstance(d, str):
                s.chars += len(d)
                s.pending_chars -= len(d)
            else:
                s.pending_tokens -= len(d)
        pending.clear()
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
        if isinstance(doc, str):
            if not doc.strip():
                continue
            s.pending_chars += len(doc)
        else:
            s.pending_tokens += len(doc)
        pending.append((s, doc))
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
                   "sources": [{"name": s.name, "input": s.describe(), "exhausted": s.done,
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
