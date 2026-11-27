"""13-gram 去污:过滤 fineweb parquet 中与评测测试集重叠的文档。

方法与 FineMath/Qwen2.5-Math 一致:
    文档与测试集共享任意 13-gram(词级、小写、去标点) -> 整篇丢弃。

两步用法:
    # 1. 先跑一次,把评测集的 13-gram 索引缓存成本地文件(几分钟)
    python scripts/decontaminate.py --build-index data/decon/eval_ngrams.txt

    # 2. 过滤 parquet 目录,输出清洗后的 parquet 到 --out-dir
    python scripts/decontaminate.py \
        --in-dir data/fineweb/sample/10BT \
        --out-dir data/fineweb-clean/10BT

注意: finemath-4plus / infiwebmath-4plus 官方已对 GSM8K/MATH/MMLU/ARC
做过同样的去污,数学语料不需要再过这个脚本,只处理 fineweb。
"""
import argparse
import glob
import os
import re

import pyarrow.parquet as pq
from datasets import load_dataset
from tqdm import tqdm

NGRAM = 13
WORD_RE = re.compile(r"[a-z0-9]+")

# 评测集清单:与项目评估目标对齐(纯英文,走 HF datasets)
EVAL_SETS = [
    # (dataset, config, split, 字段)  字段拼接题目+答案
    ("openai/gsm8k", "main", "test", ["question", "answer"]),
    ("lighteval/MATH", "lighteval/MATH", "test", ["problem", "solution"]),
    ("allenai/ai2_arc", "ARC-Challenge", "test", ["question", "choices"]),
    ("Rowan/hellaswag", None, "validation", ["ctx", "label"]),  # 文本列在 map 里取
    ("ybisk/piqa", None, "test", ["goal", "sol1", "sol2"]),
    ("cais/mmlu", "all", "test", ["question", "choices"]),
]

CACHE = "data/decon/eval_ngrams.txt"


def words(text):
    return WORD_RE.findall(text.lower())


def doc_ngrams(text):
    ws = words(text)
    return {tuple(ws[i:i + NGRAM]) for i in range(len(ws) - NGRAM + 1)}


def extract_text(ex, fields):
    parts = []
    for f in fields:
        v = ex.get(f)
        if v is None:
            continue
        if isinstance(v, list):  # choices 列表
            v = " ".join(map(str, v))
        elif isinstance(v, (int, float)):
            v = str(v)
        parts.append(str(v))
    return " ".join(parts)


def build_index():
    """汇总所有评测测试集的 13-gram,一行一个写到缓存文件。"""
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    total = 0
    with open(CACHE, "w") as f:
        for name, config, split, fields in EVAL_SETS:
            ds = load_dataset(name, config, split=split, trust_remote_code=True)
            n = 0
            for ex in tqdm(ds, desc=name):
                text = extract_text(ex, fields)
                if name.startswith("Rowan/hellaswag"):
                    # hellaswag 只有 ctx 结构,退化处理:取所有字符串字段拼接
                    text = " ".join(str(v) for v in ex.values() if isinstance(v, str))
                for g in doc_ngrams(text):
                    f.write(" ".join(g) + "\n")
                    n += 1
            total += n
            print(f"{name}: {n} n-grams")
    print(f"total {total} n-grams -> {CACHE}")


def load_index():
    grams = set()
    with open(CACHE) as f:
        for line in tqdm(f, desc="load index"):
            grams.add(tuple(line.split()))
    return grams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-index", action="store_true")
    ap.add_argument("--in-dir", help="待清洗的 parquet 目录")
    ap.add_argument("--out-dir")
    args = ap.parse_args()

    if args.build_index:
        build_index()
        return

    assert args.in_dir and args.out_dir
    if not os.path.exists(CACHE):
        raise SystemExit("先运行 --build-index 生成评测 n-gram 索引")

    grams = load_index()
    print(f"loaded {len(grams)} eval n-grams")
    os.makedirs(args.out_dir, exist_ok=True)

    kept = dropped = 0
    for path in tqdm(sorted(glob.glob(os.path.join(args.in_dir, "*.parquet")))):
        table = pq.read_table(path)
        mask = []
        texts = table.column("text").to_pylist()
        for t in texts:
            hit = not grams.isdisjoint(doc_ngrams(t))
            mask.append(not hit)
        out = table.filter(mask)
        pq.write_table(out, os.path.join(args.out_dir, os.path.basename(path)))
        kept += len(mask) - sum(1 for m in mask if not m)
        dropped += sum(1 for m in mask if not m)

    print(f"kept {kept}, dropped {dropped} "
          f"({dropped/(kept+dropped)*100:.2f}% removed)")


if __name__ == "__main__":
    main()
