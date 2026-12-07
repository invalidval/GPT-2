"""补充预取:mmlu 的 57 个科目 config + hendrycks_math 的 7 个科目 config。

mmlu 的 dataset_path 在 _default_template_yaml 里(注意:该文件名没有 .yaml 后缀,
按 *.yaml 扫描会漏掉它,导致读不到真实仓库)——0.4.3 用的是 hails/mmlu_no_train,
即 cais/mmlu 去掉 auxiliary_train 大 split 的副本。仓库从模板里读,不硬编码。
用法同 prefetch_datasets.py(走代理 + 镜像)。
"""
import glob
import sys
import time

import yaml
from datasets import load_dataset

TASKS_ROOT = "/root/evalenv-xl/lib/python3.10/site-packages/lm_eval/tasks"
RETRIES, BACKOFF = 6, 90
HENDRYCKS_SUBJECTS = [
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
]


def main():
    template = yaml.safe_load(open(f"{TASKS_ROOT}/mmlu/default/_default_template_yaml"))
    mmlu_repo = template["dataset_path"]
    print(f"mmlu 仓库(从模板读): {mmlu_repo}", flush=True)
    mmlu_names = set()
    for f in glob.glob(f"{TASKS_ROOT}/mmlu/default/mmlu_*.yaml"):
        y = yaml.safe_load(open(f))
        if isinstance(y, dict) and y.get("dataset_name"):
            mmlu_names.add(y["dataset_name"])
    jobs = [(mmlu_repo, n) for n in sorted(mmlu_names)]
    jobs += [("EleutherAI/hendrycks_math", s) for s in HENDRYCKS_SUBJECTS]
    print(f"共 {len(jobs)} 个补充组合", flush=True)
    failed = []
    for i, (path, name) in enumerate(jobs, 1):
        for attempt in range(1, RETRIES + 1):
            try:
                d = load_dataset(path, name)
                sizes = {k: len(v) for k, v in d.items()}
                print(f"[{i}/{len(jobs)}] OK {path} {name}: {sizes}", flush=True)
                break
            except Exception as e:
                msg = str(e).replace("\n", " ")[:110]
                print(f"[{i}/{len(jobs)}] retry{attempt} {path} {name}: {msg}", flush=True)
                if attempt < RETRIES:
                    time.sleep(BACKOFF)
        else:
            failed.append((path, name))
            print(f"[{i}/{len(jobs)}] FAIL {path} {name}", flush=True)
    print(f"完成,失败 {len(failed)} 个: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
