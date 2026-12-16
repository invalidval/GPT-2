"""SFT 模型的 GSM8K 评测:chatml 0-shot,批式贪心。

和 base 模型的评测(handmade_lm + lm-eval,few-shot "Question: ... Answer: ...")不同:
SFT 模型学会的是对话格式,问法必须和训练时一致——

    <|im_start|>user
    {题目}<|im_end|>
    <|im_start|>assistant
    {模型生成到这里,吐 <|im_end|> 停}

生成到 <|im_end|>(151645)停,从 "#### X" 或 "The answer is: X" 抽答案。
指标沿用 lm-eval 的定义:strict-match = 正则抽 "#### 后的数字";
flexible-extract = 取生成文本里最后一个数字。输出 json 结构与历史
group3_gsm8k_results.json 对齐,compare_results.py 可直接读。

用法(evalenv,单卡;先 --limit 30 冒烟,再去掉 --limit 全量):
    cd /workspace/chenyu/code/handmake
    CUDA_VISIBLE_DEVICES=7 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    /root/evalenv-xl/bin/python -m gpt2.eval.eval_gsm8k_chat \
        --config gpt2/configs/sft-1p7b.json \
        --ckpt /workspace/chenyu/code/ckpts/1p7b-sft/checkpoint_4599.pt \
        --out results/1p7b-sft/checkpoint_4599/gsm8k_chat_results.json \
        --limit 30
"""

import argparse
import json
import math
import os
import re

import torch

from gpt2.loader.myloader import load_model, load_tokenizer

IM_END = 151645        # <|im_end|>,SFT 学会的收尾符(注意不是 eos 151643)


def norm_num(s):
    """答案数字规范化:去千分位逗号、货币符、首尾空白(lm-eval 的处理范围)。"""
    return s.strip().replace(",", "").replace("$", "").rstrip(".")


def extract_gold(answer):
    """GSM8K 的 answer 字段形如 '...推理...\n#### 105',#### 后面是标准答案。"""
    return norm_num(answer.split("####")[-1])


def extract_pred(text):
    """从模型生成里抽答案。返回 (strict, flexible):
       strict   = 第一个 '#### 数字' 的匹配(lm-eval strict-match 的正则)
       flexible = 文本里最后一个数字(lm-eval flexible-extract 的语义)"""
    m = re.search(r"#### (-?[0-9\.\,]+)", text)
    strict = norm_num(m.group(1)) if m else ""
    nums = re.findall(r"-?[0-9][0-9\.\,]*", text)
    flexible = norm_num(nums[-1]) if nums else ""
    return strict, flexible


@torch.no_grad()
def batch_greedy(model, tokenizer, prompts, max_new, gen_batch, device):
    """批式贪心生成(继承 handmade_lm.generate_until 的正确性设计):
    每行的内容左对齐占 0..len-1 列,新 token 写到该行真实末尾(scatter),
    pad 只出现在更右侧、causal attention 下不可见——不需要 attention mask。"""
    n_ctx = model.freqs_cis.size(0)
    # 超长题面左截断(与 handmade_lm 一致):只保留最后 n_ctx - max_new 个 token,给生成留足空间。
    # GSM8K 题面短不会触发;MATH 有少数带 asy 图形代码的长题会走到这里。
    enc = [tokenizer.encode(p, add_special_tokens=False)[-(n_ctx - max_new):] for p in prompts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    results = [""] * len(enc)
    for st in range(0, len(order), gen_batch):
        chunk = order[st: st + gen_batch]
        b = len(chunk)
        W = max(len(enc[i]) for i in chunk) + max_new
        assert W <= model.freqs_cis.size(0), f"上下文+生成超过 n_ctx: {W}"
        ids = torch.full((b, W), IM_END, dtype=torch.long, device=device)
        lens = []
        for r, i in enumerate(chunk):
            ids[r, :len(enc[i])] = torch.tensor(enc[i], device=device)
            lens.append(len(enc[i]))
        gen = [[] for _ in range(b)]
        done = [False] * b
        for _ in range(max_new):
            logits = model(ids)                          # (b, W, V)
            for r in range(b):
                if done[r]:
                    continue
                nxt = int(logits[r, lens[r] - 1].argmax(-1).item())
                if nxt == IM_END or lens[r] >= W:        # 模型说"答完了"
                    done[r] = True
                    continue
                ids[r, lens[r]] = nxt
                lens[r] += 1
                gen[r].append(nxt)
            if all(done):
                break
        for r, i in enumerate(chunk):
            results[i] = tokenizer.decode(gen[r])
        print(f"  {min(st + gen_batch, len(order))}/{len(order)}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="结果 json 路径")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题(冒烟用),0 = 全部 1319 题")
    ap.add_argument("--gen-batch", type=int, default=24)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    model, cfg = load_model(args.config, args.ckpt, device=args.device)
    tokenizer = load_tokenizer(cfg)
    # 只把参数转 bf16(和 handmade_lm 一致,也和 gpt2-xl 基线评测对齐);
    # freqs_cis 等 buffer 留 fp32,RoPE 角度精度不受影响
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)

    from datasets import load_dataset
    ds = load_dataset("gsm8k", "main", split="test")
    if args.limit:
        ds = ds.select(range(args.limit))
    print(f"GSM8K test: {len(ds)} 题", flush=True)

    prompts = [f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
               for q in ds["question"]]
    golds = [extract_gold(a) for a in ds["answer"]]

    outputs = batch_greedy(model, tokenizer, prompts, args.max_new,
                           args.gen_batch, args.device)

    n_strict = n_flex = 0
    samples = []
    for q, gold, out in zip(ds["question"], golds, outputs):
        strict, flexible = extract_pred(out)
        ok_s, ok_f = strict == gold, flexible == gold
        n_strict += ok_s
        n_flex += ok_f
        if len(samples) < 8:                            # 留几条样例进 json,肉眼复查用
            samples.append({"q": q[:120], "gold": gold, "pred_strict": strict,
                            "pred_flexible": flexible, "answer_head": out[:200]})

    n = len(golds)
    p_s, p_f = n_strict / n, n_flex / n
    se = math.sqrt(p_s * (1 - p_s) / max(1, n))

    out = {
        "results": {"gsm8k_chat": {
            "exact_match,strict-match": p_s,
            "exact_match_stderr,strict-match": se,
            "exact_match,flexible-extract": p_f,
            "exact_match_stderr,flexible-extract": math.sqrt(p_f * (1 - p_f) / max(1, n)),
        }},
        "n": n, "ckpt": args.ckpt, "prompt": "chatml 0-shot, greedy, stop=<|im_end|>",
        "samples": samples,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\nstrict-match   : {p_s:.4f}  ({n_strict}/{n})")
    print(f"flexible-extract: {p_f:.4f}  ({n_flex}/{n})")
    print(f"基线(base ckpt 64999, few-shot): strict 0.0326 / flexible 0.0356")
    print(f"结果已写入 {args.out}")


if __name__ == "__main__":
    main()
