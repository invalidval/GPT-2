"""把 lm-eval 12 个任务用到的数据集全部预取进 HF 缓存。

扫描 lm_eval/tasks 下相关任务目录的 yaml,提取 (dataset_path, dataset_name) 去重,
逐个 load_dataset 触发下载;镜像 429 限流时退避重试。
用法(服务器,走代理+镜像):
  http_proxy=... https_proxy=... HF_ENDPOINT=https://hf-mirror.com \
      /root/evalenv-xl/bin/python prefetch_datasets.py
"""
import glob
import sys
import time

import yaml
from datasets import load_dataset

TASK_DIRS = [
    "arc", "hellaswag", "piqa", "openbookqa", "commonsense_qa", "super_glue",
    "mmlu", "triviaqa", "nq_open", "gsm8k", "minerva_math",
]
TASKS_ROOT = "/root/evalenv-xl/lib/python3.10/site-packages/lm_eval/tasks"
RETRIES, BACKOFF = 6, 90  # 最多 6 次,间隔 90 秒(限流窗口 5 分钟)


def collect_pairs():
    pairs = set()
    for d in TASK_DIRS:
        for f in glob.glob(f"{TASKS_ROOT}/{d}/**/*.yaml", recursive=True):
            try:
                y = yaml.safe_load(open(f))
            except Exception:
                continue
            if not isinstance(y, dict) or "dataset_path" not in y:
                continue
            pairs.add((y["dataset_path"], y.get("dataset_name")))
    return sorted(pairs, key=lambda x: (x[0], x[1] or ""))


def main():
    pairs = collect_pairs()
    print(f"共 {len(pairs)} 个 (仓库, config) 组合", flush=True)
    failed = []
    for i, (path, name) in enumerate(pairs, 1):
        for attempt in range(1, RETRIES + 1):
            try:
                d = load_dataset(path, name)
                sizes = {k: len(v) for k, v in d.items()}
                print(f"[{i}/{len(pairs)}] OK {path} {name}: {sizes}", flush=True)
                break
            except Exception as e:
                msg = str(e).replace("\n", " ")[:110]
                print(f"[{i}/{len(pairs)}] retry{attempt} {path} {name}: {msg}", flush=True)
                if attempt < RETRIES:
                    time.sleep(BACKOFF)
        else:
            failed.append((path, name))
            print(f"[{i}/{len(pairs)}] FAIL {path} {name}", flush=True)
    print(f"完成,失败 {len(failed)} 个: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
