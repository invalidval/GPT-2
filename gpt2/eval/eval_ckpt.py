"""评测自训模型的阶段性 checkpoint:同一套 lm-eval 任务与 few-shot,和 gpt2-xl 基线同表对比。

在 handmake 目录下运行(需先完成数据集预取,并开离线模式;权重建议先拷到 /dev/shm):
  CUDA_VISIBLE_DEVICES=7 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
      /root/evalenv-xl/bin/python -m gpt2.eval.eval_ckpt \
      --config gpt2/configs/gpt2-1p7b.json --ckpt /dev/shm/checkpoint_28000.pt --group 1

组定义与 eval_gpt2xl.sh 完全一致:
  1 = 0-shot 选择题七件套;2 = 5-shot MMLU/TriviaQA/NQ;3 = 数学(任务自带 few-shot)。
"""
import argparse
import json
import os
import time

from lm_eval import simple_evaluate
from lm_eval.utils import make_table

from gpt2.eval.handmade_lm import HandmadeLM
from gpt2.loader.myloader import load_model, load_tokenizer

GROUPS = {
    1: (["arc_challenge", "arc_easy", "hellaswag", "piqa", "openbookqa", "commonsense_qa", "boolq"], 0),
    2: (["mmlu", "triviaqa", "nq_open"], 5),
    3: (["gsm8k", "minerva_math"], None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--group", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--tasks", default=None, help="覆盖本组默认任务列表(逗号分隔),如 --tasks gsm8k 单独跑")
    ap.add_argument("--limit", type=int, default=None, help="每任务只评前 N 条(冒烟用)")
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--log-samples", action="store_true", help="保存逐题输出(调试答案用,文件很大)")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    t0 = time.time()
    model, cfg = load_model(args.config, args.ckpt, device="cpu")
    tokenizer = load_tokenizer(cfg)
    lm = HandmadeLM(model, tokenizer, batch_tokens=args.batch_tokens)
    print(f"模型就绪 {time.time() - t0:.0f}s", flush=True)

    tasks, nshot = GROUPS[args.group]
    if args.tasks:
        tasks = [t.strip() for t in args.tasks.split(",")]
    results = simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=nshot,
        limit=args.limit,
        log_samples=args.log_samples,
    )
    print(make_table(results))

    tag = os.path.basename(args.ckpt).replace(".pt", "")
    suffix = "_" + "-".join(tasks) if args.tasks else ""
    out_dir = args.out_dir or f"/workspace/chenyu/code/handmake/results/1p7b/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"group{args.group}{suffix}_results.json")
    with open(out, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print("saved:", out)


if __name__ == "__main__":
    main()
