"""扫描项目配置、数据集 meta.json、checkpoints、TensorBoard 事件、训练日志与 GPU 状态。"""

import glob
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from tfevents_reader import read_event_dir


STEP_LOSS_RE = re.compile(
    r"step\s+(\d+)\s*\|\s*loss\s+([0-9.eE+-]+)(?:\s*\|\s*lr\s+([0-9.eE+-]+))?"
)
VAL_LOSS_RE = re.compile(r"step\s+(\d+)\s*\|\s*val\s+loss\s+([0-9.eE+-]+)")
TOTAL_STEPS_RE = re.compile(
    r"每步\s+(\d+)\s*[×x]\s*(\d+)\s*[×x]\s*(\d+)\s*卡\s*[×x]\s*累积\s*(\d+)\s*=\s*(\d+)\s*token.*共\s*(\d+)\s*步\s*=\s*([0-9.]+)B"
)
PACK_PROGRESS_RE = re.compile(r"已处理\s+([0-9.]+[BMK]?)\s+token\s*\|\s*(.+)")
CKPT_RE = re.compile(r"checkpoint_(\d+)\.pt$")
EXCLUDED_DIRS = {"backup"}

def resolve_path(base_dir: str, p: str) -> str:
    if not p:
        return ""
    expanded = os.path.expanduser(p)
    if os.path.isabs(expanded):
        return os.path.normpath(expanded)
    return os.path.normpath(os.path.join(base_dir, expanded))


def estimate_gpt2_params(cfg: Dict[str, Any]) -> int:
    """按手写 GPT-2 结构（Conv1D, Pre-LN, 绝对位置编码, tied lm_head）估算参数量。"""
    nlayers = int(cfg.get("nlayers", 0))
    d = int(cfg.get("d_model", 0))
    v = int(cfg.get("vcb_sz", 0))
    n_ctx = int(cfg.get("n_ctx", 0))
    if not (nlayers and d and v):
        return 0
    embed = v * d + n_ctx * d
    # 每层: ln1(2d) + attn c_attn(d*3d + 3d) + c_proj(d*d + d) + ln2(2d) + mlp c_fc(d*4d + 4d) + c_proj(4d*d + d)
    per_layer = 12 * d * d + 13 * d
    final_ln = 2 * d
    return embed + nlayers * per_layer + final_ln


def scan_configs(configs_dir: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not configs_dir or not os.path.isdir(configs_dir):
        return items
    for fp in sorted(glob.glob(os.path.join(configs_dir, "*.json"))):
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        t = data.get("train", {})
        params = estimate_gpt2_params(data)
        total_steps = int(t.get("total_steps", 0) or 0)
        batch_tokens = int(t.get("batch_tokens", 0) or 0)
        items.append(
            {
                "name": os.path.basename(fp),
                "path": fp,
                "comment": data.get("_comment", ""),
                "nlayers": data.get("nlayers"),
                "d_model": data.get("d_model"),
                "n_head": data.get("n_head"),
                "n_ctx": data.get("n_ctx"),
                "vcb_sz": data.get("vcb_sz"),
                "dropout": data.get("dropout"),
                "tokenizer": data.get("tokenizer", ""),
                "estimated_params": params,
                "train": t,
                "total_tokens": total_steps * batch_tokens,
            }
        )
    return items


def scan_datasets(data_dir: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not data_dir or not os.path.isdir(data_dir):
        return items
    for meta_fp in sorted(glob.glob(os.path.join(data_dir, "*", "meta.json"))):
        pack_dir = os.path.dirname(meta_fp)
        name = os.path.basename(pack_dir)
        try:
            with open(meta_fp, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        train_bin = os.path.join(pack_dir, "train.bin")
        val_bin = os.path.join(pack_dir, "val.bin")
        train_bytes = os.path.getsize(train_bin) if os.path.isfile(train_bin) else 0
        val_bytes = os.path.getsize(val_bin) if os.path.isfile(val_bin) else 0
        mtime = os.path.getmtime(meta_fp)
        sources = meta.get("sources", [])
        total_src = sum(s.get("tokens", 0) for s in sources) or 1
        enriched_sources = []
        for s in sources:
            tok = s.get("tokens", 0)
            enriched_sources.append(
                {
                    "name": s.get("name", "unknown"),
                    "tokens": tok,
                    "ratio": round(tok / total_src, 4),
                    "exhausted": bool(s.get("exhausted", False)),
                    "input": s.get("input", s.get("files", "")),
                }
            )
        items.append(
            {
                "name": name,
                "path": pack_dir,
                "tokenizer": meta.get("tokenizer", ""),
                "eos_id": meta.get("eos_id"),
                "train_tokens": meta.get("train_tokens", 0),
                "val_tokens": meta.get("val_tokens", 0),
                "train_bytes": train_bytes,
                "val_bytes": val_bytes,
                "updated_at": mtime,
                "sources": enriched_sources,
            }
        )
    items.sort(key=lambda x: x["updated_at"], reverse=True)
    return items


def parse_train_log(filepath: str) -> Dict[str, Any]:
    """从训练 stdout 日志中提取 step/loss/lr/val_loss 曲线及元信息。"""
    metrics: Dict[str, List[Dict[str, float]]] = {}
    meta: Dict[str, Any] = {}
    if not os.path.isfile(filepath):
        return {"metrics": metrics, "meta": meta}
    mtime = os.path.getmtime(filepath)
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m_tot = TOTAL_STEPS_RE.search(line)
                if m_tot:
                    meta["micro_batch"] = int(m_tot.group(1))
                    meta["seq_len"] = int(m_tot.group(2))
                    meta["world_size"] = int(m_tot.group(3))
                    meta["grad_accum"] = int(m_tot.group(4))
                    meta["tokens_per_step"] = int(m_tot.group(5))
                    meta["total_steps"] = int(m_tot.group(6))
                    meta["total_tokens_b"] = float(m_tot.group(7))
                    continue

                m_val = VAL_LOSS_RE.search(line)
                if m_val:
                    step = int(m_val.group(1))
                    val_loss = float(m_val.group(2))
                    metrics.setdefault("val/loss", []).append(
                        {"step": step, "value": val_loss, "wall_time": mtime}
                    )
                    continue

                m_step = STEP_LOSS_RE.search(line)
                if m_step:
                    step = int(m_step.group(1))
                    loss = float(m_step.group(2))
                    metrics.setdefault("train/loss", []).append(
                        {"step": step, "value": loss, "wall_time": mtime}
                    )
                    if m_step.group(3):
                        metrics.setdefault("train/lr", []).append(
                            {"step": step, "value": float(m_step.group(3)), "wall_time": mtime}
                        )
    except OSError:
        pass
    return {"metrics": metrics, "meta": meta}


def downsample_points(points: List[Dict[str, float]], max_points: int = 800) -> List[Dict[str, float]]:
    """均匀降采样并始终保留首尾点，确保 65k 步也能在前端流畅渲染。"""
    n = len(points)
    if n <= max_points:
        return points
    step = (n - 1) / (max_points - 1)
    indices = sorted({int(round(i * step)) for i in range(max_points - 1)} | {n - 1})
    return [points[i] for i in indices]


def scan_runs(ckpt_dir: str, logs_dir: str) -> List[Dict[str, Any]]:
    """发现所有 TensorBoard 运行目录和包含训练曲线的 .log 文件。"""
    runs: List[Dict[str, Any]] = []
    seen_dirs = set()

    # 1. 扫描 ckpt_dir 下全部包含 events.out.tfevents.* 的目录
    if ckpt_dir and os.path.isdir(ckpt_dir):
        for root, dirs, files in os.walk(ckpt_dir):
            dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]   # ← 新增这两行
            ev_files = [f for f in files if f.startswith("events.out.tfevents.")]
            if not ev_files:
                continue
            if root in seen_dirs:
                continue
            seen_dirs.add(root)
            rel = os.path.relpath(root, ckpt_dir)
            mtimes = [os.path.getmtime(os.path.join(root, f)) for f in ev_files]
            sizes = [os.path.getsize(os.path.join(root, f)) for f in ev_files]
            scalars = read_event_dir(root)
            tags = sorted(scalars.keys())
            latest = {}
            max_step = 0
            total_points = 0
            for tag, pts in scalars.items():
                if pts:
                    total_points += len(pts)
                    last_pt = pts[-1]
                    latest[tag] = last_pt
                    if last_pt["step"] > max_step:
                        max_step = last_pt["step"]
            runs.append(
                {
                    "id": f"tb::{rel}",
                    "name": rel,
                    "source_type": "tensorboard",
                    "path": root,
                    "updated_at": max(mtimes) if mtimes else 0,
                    "size_bytes": sum(sizes),
                    "tags": tags,
                    "max_step": max_step,
                    "point_count": total_points,
                    "latest": latest,
                }
            )

    # 2. 扫描 logs_dir 下的 *.log，若包含 step/loss 行也作为可读数据源
    if logs_dir and os.path.isdir(logs_dir):
        for fp in sorted(glob.glob(os.path.join(logs_dir, "*.log"))):
            parsed = parse_train_log(fp)
            metrics = parsed["metrics"]
            if not metrics:
                continue
            name = os.path.basename(fp)
            latest = {}
            max_step = 0
            total_points = 0
            for tag, pts in metrics.items():
                if pts:
                    total_points += len(pts)
                    latest[tag] = pts[-1]
                    if pts[-1]["step"] > max_step:
                        max_step = pts[-1]["step"]
            runs.append(
                {
                    "id": f"log::{name}",
                    "name": name,
                    "source_type": "log",
                    "path": fp,
                    "updated_at": os.path.getmtime(fp),
                    "size_bytes": os.path.getsize(fp),
                    "tags": sorted(metrics.keys()),
                    "max_step": max_step,
                    "point_count": total_points,
                    "latest": latest,
                    "meta": parsed["meta"],
                }
            )

    runs.sort(key=lambda x: (x["point_count"] > 0, x["updated_at"]), reverse=True)
    return runs


def load_run_series(
    run_id: str, ckpt_dir: str, logs_dir: str, max_points: int = 800
) -> Optional[Dict[str, Any]]:
    if run_id.startswith("tb::"):
        rel = run_id[4:]
        target = os.path.normpath(os.path.join(ckpt_dir, rel))
        if not target.startswith(os.path.normpath(ckpt_dir)):
            return None
        if not os.path.isdir(target):
            return None
        raw = read_event_dir(target)
        series = {tag: downsample_points(pts, max_points) for tag, pts in raw.items()}
        return {"id": run_id, "source_type": "tensorboard", "path": target, "series": series}

    if run_id.startswith("log::"):
        name = run_id[5:]
        target = os.path.normpath(os.path.join(logs_dir, name))
        if not target.startswith(os.path.normpath(logs_dir)):
            return None
        if not os.path.isfile(target):
            return None
        parsed = parse_train_log(target)
        series = {tag: downsample_points(pts, max_points) for tag, pts in parsed["metrics"].items()}
        return {
            "id": run_id,
            "source_type": "log",
            "path": target,
            "series": series,
            "meta": parsed["meta"],
        }
    return None


def scan_checkpoints(ckpt_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    """按实验子目录汇总 checkpoint_*.pt。"""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return grouped
    for root, dirs, files in os.walk(ckpt_dir):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]
        rel = os.path.relpath(root, ckpt_dir)
        group_name = "root" if rel == "." else rel.split(os.sep)[0]
        for f in files:
            m = CKPT_RE.match(f)
            if not m:
                continue
            fp = os.path.join(root, f)
            grouped.setdefault(group_name, []).append(
                {
                    "file": f,
                    "step": int(m.group(1)),
                    "size_bytes": os.path.getsize(fp),
                    "updated_at": os.path.getmtime(fp),
                    "path": fp,
                }
            )
    for k in grouped:
        grouped[k].sort(key=lambda x: x["step"], reverse=True)
    return grouped


def scan_logs(logs_dir: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not logs_dir or not os.path.isdir(logs_dir):
        return items
    for fp in sorted(glob.glob(os.path.join(logs_dir, "*.log"))):
        try:
            st = os.stat(fp)
            items.append(
                {
                    "name": os.path.basename(fp),
                    "path": fp,
                    "size_bytes": st.st_size,
                    "updated_at": st.st_mtime,
                }
            )
        except OSError:
            continue
    items.sort(key=lambda x: x["updated_at"], reverse=True)
    return items


def tail_log_file(logs_dir: str, filename: str, lines: int = 120) -> Optional[Dict[str, Any]]:
    if not logs_dir or not filename:
        return None
    target = os.path.normpath(os.path.join(logs_dir, os.path.basename(filename)))
    if not target.startswith(os.path.normpath(logs_dir)) or not os.path.isfile(target):
        return None
    lines = max(10, min(lines, 1000))
    try:
        with open(target, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            chunk_size = min(size, lines * 256 + 8192)
            f.seek(max(0, size - chunk_size))
            raw = f.read().decode("utf-8", errors="replace")
        all_lines = raw.splitlines()
        return {
            "name": os.path.basename(target),
            "path": target,
            "size_bytes": size,
            "updated_at": os.path.getmtime(target),
            "lines": all_lines[-lines:],
        }
    except OSError:
        return None


def scan_eval_results(results_dir: str) -> Dict[str, Any]:
    """扫描 lm-evaluation-harness 的输出 JSON，按「模型 × 运行」聚合各评测任务的分数。

    目录约定：results_dir/<模型名>/<运行名>/results_*.json
    运行名通常是 checkpoint_24000 这类标签（同一模型不同 ckpt 评测多次），
    也可以是 lm-eval 0.4.3 自动生成的 model_args 清洗目录。
    同一 (模型, 运行, 任务) 出现多个时间戳文件时保留修改时间最新的一份。
    """
    empty: Dict[str, Any] = {"available": False, "results_dir": results_dir or "", "models": {}}
    if not results_dir or not os.path.isdir(results_dir):
        return empty

    models: Dict[str, Any] = {}
    pattern = os.path.join(results_dir, "*", "**", "*.json")
    for fp in sorted(glob.glob(pattern, recursive=True)):
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        res = data.get("results")
        if not isinstance(res, dict) or not res:
            continue  # 不是 lm-eval 的结果文件
        # 自写评测脚本(eval_math_chat)的分科成绩在顶层 per_subject 里,
        # 展开成独立任务(math_chat_algebra 等),任务名带 _chat 后缀与 few-shot 版区分
        for sub, m in (data.get("per_subject") or {}).items():
            if not isinstance(m, dict) or m.get("acc") is None:
                continue
            acc, n = float(m["acc"]), int(m.get("n") or 0)
            se = (acc * (1 - acc) / n) ** 0.5 if n else 0.0
            res.setdefault(f"math_chat_{sub}", {"exact_match,none": acc,
                                                "exact_match_stderr,none": se})
        rel = os.path.relpath(fp, results_dir)
        parts = rel.split(os.sep)
        model = parts[0]
        run_label = os.sep.join(parts[1:-1]) or "default"
        try:
            mtime = os.path.getmtime(fp)
        except OSError:
            continue
        nshot = data.get("n-shot") if isinstance(data.get("n-shot"), dict) else {}

        entry = models.setdefault(model, {"tasks": {}, "runs": set(), "updated_at": 0.0})
        entry["runs"].add(run_label)
        entry["updated_at"] = max(entry["updated_at"], mtime)
        for task, metrics in res.items():
            if not isinstance(metrics, dict):
                continue
            cleaned: Dict[str, float] = {}
            for k, v in metrics.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                key = k[: -len(",none")] if k.endswith(",none") else k
                head = key.split(",")[0]
                if not head or head == "alias" or head.endswith("_stderr"):
                    continue
                cleaned[key] = float(v)
            if not cleaned:
                continue
            shot = nshot.get(task)
            record = {
                "metrics": cleaned,
                "few_shot": int(shot) if isinstance(shot, (int, float)) and not isinstance(shot, bool) else None,
                "mtime": mtime,
            }
            task_entry = entry["tasks"].setdefault(task, {"runs": {}})
            prev = task_entry["runs"].get(run_label)
            if prev is None or mtime >= prev["mtime"]:
                task_entry["runs"][run_label] = record

    for entry in models.values():
        entry["runs"] = sorted(entry["runs"])
    return {"available": True, "results_dir": results_dir, "models": models}


def query_gpu_status() -> Dict[str, Any]:
    """调用 nvidia-smi 读取实时显卡状态；本地 Mac 或无卡环境自动降级。"""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return {"available": False, "gpus": [], "checked_at": time.time()}

    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            mem_used = float(parts[2])
            mem_total = float(parts[3])
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "mem_used_mb": mem_used,
                    "mem_total_mb": mem_total,
                    "mem_pct": round(mem_used / max(1.0, mem_total) * 100, 1),
                    "util_pct": float(parts[4]) if parts[4] not in ("", "N/A", "[N/A]") else 0.0,
                    "temp_c": float(parts[5]) if parts[5] not in ("", "N/A", "[N/A]") else 0.0,
                    "power_w": parts[6] if len(parts) > 6 else "",
                }
            )
        except ValueError:
            continue
    return {"available": True, "gpus": gpus, "checked_at": time.time()}
