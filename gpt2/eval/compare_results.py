"""对比两个 checkpoint 的全部评测结果(28000 vs 36000 等)。用法:
  python compare_results.py <旧目录> <新目录>
"""
import glob
import json
import sys


def load(pat):
    out = {}
    for f in glob.glob(pat):
        r = json.load(open(f))
        for t, v in r.get("results", r).items():
            if t.startswith("mmlu_"):
                continue
            for k in ("exact_match,none", "exact_match,strict-match", "acc_norm,none", "acc,none"):
                if k in v:
                    out[t] = round(v[k], 4)
                    break
    return out


def fmt(x):
    return "-" if x is None else f"{x:.4f}"


old = load(sys.argv[1] + "/group*_results.json")
new = load(sys.argv[2] + "/group*_results.json")
print(f"{'task':36s} {'old':>8s} {'new':>8s}")
for t in sorted(set(old) | set(new)):
    a, b = old.get(t), new.get(t)
    print(f"{t:36s} {fmt(a):>8s} {fmt(b):>8s}")
