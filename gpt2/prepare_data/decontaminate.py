"""13-gram 去污:删掉语料里与评测测试集有重叠的文档。

判定方法与 GPT-3 / FineMath 一致:
    文本切成小写的词(只保留字母和数字)。文档与任一评测集有 13 个连续的词相同,
    整篇文档丢弃。

用法(第 1 步只需要做一次):
    # 1. 下载评测集,建索引
    python -m gpt2.prepare_data.decontaminate --build-index

    # 2. 清洗一个 parquet 目录,结果写到另一个目录(文件名不变,只保留 text 列)
    python -m gpt2.prepare_data.decontaminate \
        --in-dir /cloud/text/opendata/fineweb/sample/10BT \
        --out-dir /workspace/chenyu/code/data/fineweb-clean-10bt

索引建好之后再加评测集,就要把清洗重做一遍。所以第 1 步之前先确认下面的清单。
"""
import argparse
import glob
import multiprocessing as mp
import os
import re
import time

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from tqdm import tqdm

NGRAM = 13
WORD_RE = re.compile(r"[a-z0-9]+")

DATA_ROOT = "/workspace/chenyu/code/data"
DEFAULT_INDEX = os.path.join(DATA_ROOT, "decon", "eval_ngrams.txt")

# (名字, 候选仓库名(依次尝试), config, split, 要拼进索引的字段)
# 必须加载成功的:已经确定要汇报的评测集。任何一个失败,索引都不会生成。
CORE_EVAL_SETS = [
    ("gsm8k", ["openai/gsm8k"], "main", "test", ["question", "answer"]),
    ("math_algebra", ["EleutherAI/hendrycks_math"], "algebra", "test", ["problem", "solution"]),
    ("math_counting", ["EleutherAI/hendrycks_math"], "counting_and_probability", "test", ["problem", "solution"]),
    ("math_geometry", ["EleutherAI/hendrycks_math"], "geometry", "test", ["problem", "solution"]),
    ("math_intermediate_algebra", ["EleutherAI/hendrycks_math"], "intermediate_algebra", "test", ["problem", "solution"]),
    ("math_number_theory", ["EleutherAI/hendrycks_math"], "number_theory", "test", ["problem", "solution"]),
    ("math_prealgebra", ["EleutherAI/hendrycks_math"], "prealgebra", "test", ["problem", "solution"]),
    ("math_precalculus", ["EleutherAI/hendrycks_math"], "precalculus", "test", ["problem", "solution"]),
    ("mmlu", ["cais/mmlu"], "all", "test", ["question", "choices"]),
    ("arc_challenge", ["allenai/ai2_arc"], "ARC-Challenge", "test", ["question", "choices"]),
    ("hellaswag", ["hellaswag", "Rowan/hellaswag"], None, "validation", ["ctx", "endings"]),
    ("piqa", ["piqa", "ybisk/piqa"], None, "validation", ["goal", "sol1", "sol2"]),
]
# QA 类的:现在放进索引,之后直接评测时数据才是干净的。加载失败只告警。
QA_EVAL_SETS = [
    ("arc_easy", ["allenai/ai2_arc"], "ARC-Easy", "test", ["question", "choices"]),
    ("openbookqa", ["allenai/openbookqa"], "main", "test", ["question_stem", "choices"]),
    ("commonsense_qa", ["tau/commonsense_qa", "commonsense_qa"], None, "validation",
     ["question", "choices"]),
    ("boolq", ["google/boolq"], None, "validation", ["passage", "question"]),
    ("triviaqa", ["mandarjoshi/trivia_qa"], "rc.nocontext", "validation", ["question"]),
    ("nq_open", ["google-research-datasets/nq_open"], None, "validation", ["question", "answer"])
]

_GRAMS = None      # 子进程通过 fork 继承,不用每个进程各自读一遍索引


def ngrams(text):
    ws = WORD_RE.findall(text.lower())
    return (" ".join(ws[i:i + NGRAM]) for i in range(len(ws) - NGRAM + 1))


def extract_text(ex, fields):
    """把一条评测题拼成一段文本。返回 (文本, 这条里缺失的字段)。"""
    parts, missing = [], []
    for f in fields:
        v = ex.get(f)
        if v is None:
            missing.append(f)
            continue
        for x in (v.values() if isinstance(v, dict) else [v]):      # choices 是 {text: [...], label: [...]}
            seq = x if isinstance(x, (list, tuple)) else [x]
            parts += [str(y) for y in seq]
    return " ".join(parts), missing


def load_eval_set(ids, config, split, tries=5):
    """加载评测集。被限流(429)或连接抖动时等一会儿再试。

    返回 (数据集, 错误列表);全部尝试都失败时数据集为 None。
    """
    errors = []
    for attempt in range(tries):
        for ds_id in ids:
            try:
                return load_dataset(ds_id, config, split=split), errors
            except Exception as e:        # 仓库名失效、config 不存在、限流、连接失败等
                errors.append(f"{ds_id}: {type(e).__name__}: {str(e)[:150]}")
        if attempt < tries - 1:
            wait = 15 * (attempt + 1)     # 15s、30s、45s、60s
            print(f"    加载失败,{wait}s 后重试({attempt + 2}/{tries})", flush=True)
            time.sleep(wait)
    return None, errors


def add_eval_set(grams, entry):
    """把一个评测集的 n-gram 并入 grams。成功返回 None,失败返回原因。"""
    name, ids, config, split, fields = entry
    ds, errors = load_eval_set(ids, config, split)
    if ds is None:
        return "加载失败: " + " | ".join(dict.fromkeys(errors))

    missing, n, n_words, before = set(), 0, 0, len(grams)
    for ex in ds:
        text, miss = extract_text(ex, fields)
        missing |= set(miss)
        ws = WORD_RE.findall(text.lower())
        n += 1
        n_words += len(ws)
        grams.update(" ".join(ws[i:i + NGRAM]) for i in range(len(ws) - NGRAM + 1))
    if missing:
        cols = getattr(ds, "column_names", None) or (list(ds[0].keys()) if len(ds) else [])
        return f"字段不存在: {sorted(missing)}(实际字段: {cols})"
    if n_words < 5 * max(1, n):           # 取到的文字太短,多半是取错了字段
        return f"取到的文字平均只有 {n_words / max(1, n):.1f} 个词"
    print(f"  {name}: {n} 条,平均 {n_words / max(1, n):.0f} 个词,新增 {len(grams) - before} 个 n-gram",
          flush=True)
    return None


def build_index(index_path, with_qa=True):
    """汇总所有评测集的 n-gram。必选项全部成功才把索引放到 index_path。"""
    tmp = index_path + ".tmp"
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    grams, failed = set(), []
    groups = [("必选", CORE_EVAL_SETS, True)]
    if with_qa:
        groups.append(("QA 可选", QA_EVAL_SETS, False))

    for group, entries, required in groups:
        print(f"[{group}]", flush=True)
        for entry in entries:
            why = add_eval_set(grams, entry)
            if why:
                failed.append((entry[0], required, why))
                print(f"  {entry[0]}: 失败({group}) -> {why}", flush=True)
            time.sleep(5)      # 评测集之间隔一会儿,避免被镜像限流

    with open(tmp, "w") as f:
        for g in sorted(grams):
            f.write(g + "\n")

    core_failed = [name for name, required, _ in failed if required]
    print(f"\n索引共 {len(grams)} 个 n-gram")
    if core_failed:
        print(f"必选项失败: {core_failed}\n索引没有启用(只写到了 {tmp})。修好清单后重新运行。")
        return 1
    qa_failed = [name for name, required, _ in failed if not required]
    if qa_failed:
        print(f"QA 可选项失败(不影响使用,但这些评测集的数据没有去污): {qa_failed}")
    os.replace(tmp, index_path)
    print(f"索引已生成: {index_path}")
    return 0


def load_index(path):
    with open(path) as f:
        return set(line.rstrip("\n") for line in f)


def filter_file(task):
    """清洗一个 parquet:返回 (保留的文档数, 总文档数)。"""
    path, out_dir = task
    kept = total = 0
    kept_batches = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=20000, columns=["text"]):
        mask = [not any(g in _GRAMS for g in ngrams(t or "")) for t in batch.column("text").to_pylist()]
        kept += sum(mask)
        total += len(mask)
        kept_batches.append(batch.filter(pa.array(mask)))
    table = pa.Table.from_batches(kept_batches, schema=kept_batches[0].schema)
    pq.write_table(table, os.path.join(out_dir, os.path.basename(path)), row_group_size=20000)
    return kept, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-index", action="store_true",
                    help="下载评测集并生成索引")
    ap.add_argument("--no-qa", action="store_true",
                    help="建索引时不加 QA 评测集")
    ap.add_argument("--index", default=DEFAULT_INDEX)
    ap.add_argument("--in-dir", help="待清洗的 parquet 目录")
    ap.add_argument("--out-dir", help="清洗结果输出目录")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = ap.parse_args()

    if args.build_index:
        raise SystemExit(build_index(args.index, with_qa=not args.no_qa))

    if not (args.in_dir and args.out_dir):
        ap.error("需要 --in-dir 和 --out-dir")
    if not os.path.exists(args.index):
        raise SystemExit(f"找不到索引 {args.index},先运行 --build-index")
    if os.path.abspath(args.out_dir) == os.path.abspath(args.in_dir):
        raise SystemExit("--out-dir 不能和 --in-dir 相同,否则会覆盖原始数据")
    files = sorted(glob.glob(os.path.join(args.in_dir, "*.parquet")))
    if not files:
        raise SystemExit(f"{args.in_dir} 下没有 parquet 文件")

    global _GRAMS
    _GRAMS = load_index(args.index)
    print(f"索引 {len(_GRAMS)} 个 n-gram;清洗 {len(files)} 个文件,{args.workers} 个进程", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)

    kept = total = 0
    with mp.get_context("fork").Pool(args.workers) as pool:
        for k, t in tqdm(pool.imap(filter_file, [(f, args.out_dir) for f in files]),
                         total=len(files), desc="filter"):
            kept += k
            total += t
    print(f"保留 {kept} / {total} 篇,删除 {total - kept} 篇"
          f"({(total - kept) / max(1, total) * 100:.2f}%)")


if __name__ == "__main__":
    main()
