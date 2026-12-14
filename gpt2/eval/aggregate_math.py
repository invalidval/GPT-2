"""把拆科跑的 minerva_math 七个结果按题数加权聚合成总分(与 lm-eval 组聚合一致)。
用法: python aggregate_math.py <结果目录>     # 目录里需有 group3_minerva_math_*_results.json
不带参数时打印 28000/36000 对照(校验用)。
"""
import glob
import json
import sys

COUNTS = {
    "minerva_math_algebra": 1187,
    "minerva_math_counting_and_prob": 474,
    "minerva_math_geometry": 479,
    "minerva_math_intermediate_algebra": 903,
    "minerva_math_num_theory": 540,
    "minerva_math_prealgebra": 871,
    "minerva_math_precalc": 546,
}


def load_subjects(pattern):
    out = {}
    for f in glob.glob(pattern):
        r = json.load(open(f))
        for t, v in r.get("results", r).items():
            if t in COUNTS:
                out[t] = v["exact_match,none"]
    return out


def agg(d):
    return sum(d[t] * n for t, n in COUNTS.items()) / sum(COUNTS.values())


def aggregate_dir(res_dir):
    new = load_subjects(f"{res_dir}/group3_minerva_math_*_results.json")
    if len(new) != 7:
        print(f"[跳过] {res_dir} 只有 {len(new)}/7 科")
        return
    print(f"{res_dir} 加权聚合 minerva_math = {agg(new):.4f}")
    for t in sorted(COUNTS):
        print(f"  {t:34s} {new[t]:.4f}")
    out = {"results": {
        "minerva_math": {"exact_match,none": agg(new),
                         "exact_match_stderr,none": 0.0,
                         "comment": "7 subjects micro-averaged by test-set size; per-subject jsons alongside"}}}
    with open(f"{res_dir}/group3_minerva_math_results.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved aggregate -> group3_minerva_math_results.json")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        aggregate_dir(sys.argv[1])
    else:
        base = "/workspace/chenyu/code/handmake/results/1p7b"
        old_full = json.load(open(f"{base}/checkpoint_28000/group3_minerva_math_results.json"))
        old = {t: v["exact_match,none"]
               for t, v in old_full["results"].items() if t in COUNTS}
        print(f"28000 加权聚合(校验官方值): {agg(old):.4f}")
