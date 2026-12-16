"""SFT 模型的 MATH(minerva_math 同款数据)评测:chatml 0-shot,批式贪心。

与 eval_gsm8k_chat.py 同一套流程,只换了数据集和答案抽取:
  gold    = 标准解答 solution 里 \\boxed{...} 的内容
  模型答案 = 生成里最后一个 \\boxed{...};没有则退到 "The answer is:" 后的内容
  规范化   = 去 $、\\left、\\right、空白,\\dfrac/\\tfrac 统一成 \\frac
             (与 lm-eval minerva_math 的字符串规范化对齐;不做 sympy 语义等价,纯字符串比较)

用法(evalenv,单卡;先 --limit 100 冒烟):
    cd /workspace/chenyu/code/handmake
    CUDA_VISIBLE_DEVICES=7 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    /root/evalenv-xl/bin/python -m gpt2.eval.eval_math_chat \
        --config gpt2/configs/sft-mix-1p7b.json \
        --ckpt /workspace/chenyu/code/ckpts/1p7b-sft-mix/checkpoint_5699.pt \
        --out results/1p7b-sft-mix/checkpoint_5699/math_chat_results.json \
        --limit 100
"""

import argparse
import json
import math
import os
import re

import torch

from gpt2.loader.myloader import load_model, load_tokenizer
from gpt2.eval.eval_gsm8k_chat import batch_greedy       # 同一套批式贪心生成

SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
            "number_theory", "prealgebra", "precalculus"]


def norm(s):
    """LaTeX 答案规范化:统一分数写法、去修饰命令和空白。"""
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    for tok in ["\\left", "\\right", "$", "\\!", "\\,", "\\;", "\\quad", " ", "\n", "~"]:
        s = s.replace(tok, "")
    return s.strip(".")


def last_boxed(s):
    """取最后一个 \\boxed{...} 的内容,大括号配对计数处理嵌套。"""
    i = s.rfind("\\boxed")
    if i < 0:
        return ""
    j = s.find("{", i)
    if j < 0:
        return ""
    depth, k = 0, j
    while k < len(s):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1: k]
        k += 1
    return ""


def extract_pred(text):
    """模型答案:优先最后的 \\boxed,退到 'The answer is:' 后的内容。"""
    b = last_boxed(text)
    if b:
        return b
    m = re.findall(r"The answer is:?\s*(.+?)(?:\.|$)", text)
    if m:
        return m[-1].strip()
    nums = re.findall(r"-?[0-9][0-9/\.\,]*", text)
    return nums[-1] if nums else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="每科最多跑 N 题(冒烟用),0 = 全部")
    ap.add_argument("--subject", default=None, help="只跑一科(如 algebra);默认 7 科全跑")
    ap.add_argument("--gen-batch", type=int, default=24)
    ap.add_argument("--max-new", type=int, default=512)   # MATH 的 CoT 比 GSM8K 长
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    model, cfg = load_model(args.config, args.ckpt, device=args.device)
    tokenizer = load_tokenizer(cfg)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)

    from datasets import load_dataset
    subjects = [args.subject] if args.subject else SUBJECTS
    problems, golds, subj_of = [], [], []
    for sub in subjects:
        ds = load_dataset("EleutherAI/hendrycks_math", sub, split="test")
        if args.limit:
            ds = ds.select(range(min(args.limit, len(ds))))
        for r in ds:
            problems.append(r["problem"])
            golds.append(norm(last_boxed(r["solution"])))
            subj_of.append(sub)
        print(f"{sub}: 累计 {len(problems)} 题", flush=True)

    prompts = [f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
               for q in problems]

    # 断点续跑:逐题结果落盘到 partial jsonl(每块生成完就写 + flush)。
    # 中途崩溃(如共享 GPU 的邻居引发 CUDA 错误)重跑时自动从断点继续,只丢最后一块。
    partial = os.path.splitext(args.out)[0] + ".partial.jsonl"
    n_done = 0
    if os.path.exists(partial):
        with open(partial) as f:
            n_done = sum(1 for _ in f)
        print(f"断点续跑:{partial} 已有 {n_done} 题,从第 {n_done} 题继续", flush=True)

    CHUNK = args.gen_batch * 20            # 约 480 题一块,块间落盘
    with open(partial, "a") as fpart:
        for st in range(n_done, len(problems), CHUNK):
            idx = list(range(st, min(st + CHUNK, len(problems))))
            outs = batch_greedy(model, tokenizer, [prompts[i] for i in idx],
                                args.max_new, args.gen_batch, args.device)
            for i, out in zip(idx, outs):
                fpart.write(json.dumps({
                    "i": i, "sub": subj_of[i], "gold": golds[i],
                    "pred": norm(extract_pred(out)),
                    "head": out[:200],
                }, ensure_ascii=False) + "\n")
            fpart.flush()
            print(f"  {min(st + CHUNK, len(problems))}/{len(problems)} 已落盘", flush=True)

    with open(partial) as f:               # 从落盘记录汇总(含续跑前完成的部分)
        recs = [json.loads(line) for line in f]
    per_subj = {s: [0, 0] for s in subjects}
    for r in recs:
        ok = r["pred"] == r["gold"] and r["gold"] != ""
        per_subj[r["sub"]][0] += ok
        per_subj[r["sub"]][1] += 1
    samples = [{"q": problems[r["i"]][:120], "gold": r["gold"], "pred": r["pred"],
                "answer_head": r["head"]} for r in recs[:8]]

    n = len(problems)
    n_ok = sum(v[0] for v in per_subj.values())
    acc = n_ok / n
    out = {
        "results": {"math_chat": {
            "exact_match,none": acc,
            "exact_match_stderr,none": math.sqrt(acc * (1 - acc) / max(1, n)),
        }},
        "per_subject": {s: {"acc": round(v[0] / v[1], 4), "n": v[1]} for s, v in per_subj.items()},
        "n": n, "ckpt": args.ckpt, "prompt": "chatml 0-shot, greedy, stop=<|im_end|>",
        "samples": samples,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\nMATH 总分: {acc:.4f}  ({n_ok}/{n})")
    for s in subjects:
        v = per_subj[s]
        print(f"  {s:22s} {v[0]/v[1]:.4f}  ({v[0]}/{v[1]})")
    print(f"参照:base 64999 minerva_math(few-shot)= 0.035")
    print(f"结果已写入 {args.out}")


if __name__ == "__main__":
    main()
