#!/usr/bin/env python3
"""轻量零依赖预训练实验看板服务端（纯 Python 标准库）。

特点：
- 零第三方依赖，可放在个人云存储卷中直接用系统 python3 或 venv 启动，容器重建不受影响。
- 自动读取 gpt2/configs/*.json、data/*/meta.json、ckpts/**/events.out.tfevents.*、
  checkpoints、训练日志与 nvidia-smi 实时状态。
- 支持网页端直接增删改实验记录并原子写入 experiments.json（持久保存在云存储卷）。
"""

import argparse
import datetime
import json
import mimetypes
import os
import socket
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
if DASHBOARD_DIR not in sys.path:
    sys.path.insert(0, DASHBOARD_DIR)

from data_scanner import (  # noqa: E402
    load_run_series,
    query_gpu_status,
    resolve_path,
    scan_checkpoints,
    scan_configs,
    scan_datasets,
    scan_eval_results,
    scan_logs,
    scan_runs,
    tail_log_file,
)


def get_lan_ips():
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.5)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            ips.append(ip)
    except OSError:
        pass
    try:
        hostname_ips = socket.gethostbyname_ex(socket.gethostname())[2]
        for ip in hostname_ips:
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return ips


class DashboardContext:
    def __init__(self, cfg: Dict[str, Any], base_dir: str):
        self.cfg = cfg
        self.base_dir = base_dir
        paths = cfg.get("paths", {})
        self.configs_dir = resolve_path(base_dir, paths.get("configs_dir", "../gpt2/configs"))
        self.data_dir = resolve_path(base_dir, paths.get("data_dir", "../../data"))
        self.ckpt_dir = resolve_path(base_dir, paths.get("ckpt_dir", "../../ckpts"))
        self.logs_dir = resolve_path(base_dir, paths.get("logs_dir", ".."))
        self.results_dir = resolve_path(base_dir, paths.get("results_dir", "../results"))
        self.experiments_file = resolve_path(
            base_dir, paths.get("experiments_file", "./experiments.json")
        )
        self.static_dir = os.path.join(DASHBOARD_DIR, "static")
        self.lock = threading.Lock()
        self.lan_ips = get_lan_ips()
        self.hostname = socket.gethostname()

    def load_experiments(self) -> Dict[str, Any]:
        with self.lock:
            if not os.path.isfile(self.experiments_file):
                return {"updated_at": "", "experiments": []}
            try:
                with open(self.experiments_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict) or not isinstance(data.get("experiments"), list):
                    return {"updated_at": "", "experiments": []}
                return data
            except (OSError, json.JSONDecodeError):
                return {"updated_at": "", "experiments": []}

    def save_experiments(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            os.makedirs(os.path.dirname(self.experiments_file) or ".", exist_ok=True)
            payload["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
            tmp_path = f"{self.experiments_file}.{os.getpid()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.experiments_file)
            return payload

    def upsert_experiment(self, exp: Dict[str, Any]) -> Dict[str, Any]:
        store = self.load_experiments()
        exps = store.get("experiments", [])
        exp_id = str(exp.get("id") or "").strip()
        if not exp_id:
            exp_id = f"exp-{uuid.uuid4().hex[:8]}"
            exp["id"] = exp_id
        if not exp.get("created_at"):
            exp["created_at"] = datetime.date.today().isoformat()
        exp["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

        replaced = False
        for i, item in enumerate(exps):
            if item.get("id") == exp_id:
                exps[i] = exp
                replaced = True
                break
        if not replaced:
            exps.insert(0, exp)
        store["experiments"] = exps
        self.save_experiments(store)
        return exp

    def delete_experiment(self, exp_id: str) -> bool:
        store = self.load_experiments()
        exps = store.get("experiments", [])
        new_exps = [e for e in exps if e.get("id") != exp_id]
        if len(new_exps) == len(exps):
            return False
        store["experiments"] = new_exps
        self.save_experiments(store)
        return True

    def build_overview(self) -> Dict[str, Any]:
        configs = scan_configs(self.configs_dir)
        datasets = scan_datasets(self.data_dir)
        runs = scan_runs(self.ckpt_dir, self.logs_dir)
        checkpoints = scan_checkpoints(self.ckpt_dir)
        logs = scan_logs(self.logs_dir)
        gpu = query_gpu_status()
        exp_store = self.load_experiments()

        return {
            "server": {
                "title": self.cfg.get("title", "GPT-2 Pretrain Lab"),
                "subtitle": self.cfg.get("subtitle", ""),
                "hostname": self.hostname,
                "lan_ips": self.lan_ips,
                "port": self.cfg.get("port", 8080),
                "refresh_interval_sec": self.cfg.get("refresh_interval_sec", 10),
                "tensorboard_url": self.cfg.get("tensorboard_url", ""),
                "timestamp": time.time(),
                "paths": {
                    "configs_dir": self.configs_dir,
                    "data_dir": self.data_dir,
                    "ckpt_dir": self.ckpt_dir,
                    "logs_dir": self.logs_dir,
                    "results_dir": self.results_dir,
                    "experiments_file": self.experiments_file,
                },
            },
            "experiments": exp_store.get("experiments", []),
            "experiments_updated_at": exp_store.get("updated_at", ""),
            "configs": configs,
            "datasets": datasets,
            "runs": runs,
            "checkpoints": checkpoints,
            "logs": logs,
            "gpu": gpu,
            "eval_results": scan_eval_results(self.results_dir),
        }


def make_handler(ctx: DashboardContext):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # 精简访问日志，避免刷屏
            if os.environ.get("DASHBOARD_VERBOSE") == "1":
                super().log_message(fmt, *args)

        def _send_json(self, obj: Any, status: int = 200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, filepath: str):
            try:
                with open(filepath, "rb") as f:
                    data = f.read()
            except OSError:
                self._send_json({"error": "Not found"}, status=404)
                return
            mime, _ = mimetypes.guess_type(filepath)
            if not mime:
                mime = "application/octet-stream"
            if mime.startswith("text/") or mime in ("application/javascript", "application/json"):
                mime = f"{mime}; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> Any:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0 or length > 2 * 1024 * 1024:
                return None
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/api/overview":
                self._send_json(ctx.build_overview())
                return

            if path == "/api/run":
                run_id = (qs.get("id") or [""])[0]
                try:
                    max_points = int((qs.get("max_points") or ["800"])[0])
                except ValueError:
                    max_points = 800
                max_points = max(50, min(max_points, 5000))
                data = load_run_series(run_id, ctx.ckpt_dir, ctx.logs_dir, max_points=max_points)
                if data is None:
                    self._send_json({"error": "Run not found"}, status=404)
                    return
                self._send_json(data)
                return

            if path == "/api/log":
                name = (qs.get("name") or [""])[0]
                try:
                    lines = int((qs.get("lines") or ["150"])[0])
                except ValueError:
                    lines = 150
                data = tail_log_file(ctx.logs_dir, name, lines=lines)
                if data is None:
                    self._send_json({"error": "Log file not found"}, status=404)
                    return
                self._send_json(data)
                return

            if path == "/api/gpu":
                self._send_json(query_gpu_status())
                return

            # 静态前端文件
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            if rel.startswith("static/"):
                rel = rel[len("static/") :]
            target = os.path.normpath(os.path.join(ctx.static_dir, rel))
            if not target.startswith(os.path.normpath(ctx.static_dir)) or not os.path.isfile(target):
                self._send_json({"error": "Not found"}, status=404)
                return
            self._send_file(target)

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/experiments":
                try:
                    body = self._read_json_body()
                except (ValueError, UnicodeDecodeError):
                    self._send_json({"error": "Invalid JSON body"}, status=400)
                    return
                if not isinstance(body, dict) or not str(body.get("name", "")).strip():
                    self._send_json({"error": "Experiment name is required"}, status=400)
                    return
                saved = ctx.upsert_experiment(body)
                self._send_json({"ok": True, "experiment": saved})
                return
            self._send_json({"error": "Not found"}, status=404)

        def do_DELETE(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.startswith("/api/experiments/"):
                exp_id = urllib.parse.unquote(parsed.path[len("/api/experiments/") :])
                ok = ctx.delete_experiment(exp_id)
                if not ok:
                    self._send_json({"error": "Experiment not found"}, status=404)
                    return
                self._send_json({"ok": True, "deleted": exp_id})
                return
            self._send_json({"error": "Not found"}, status=404)

    return Handler


def load_config(config_path: str) -> Dict[str, Any]:
    if config_path and os.path.isfile(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"host": "0.0.0.0", "port": 8080, "paths": {}}


def main():
    ap = argparse.ArgumentParser(description="GPT-2 预训练实验看板服务（零依赖纯标准库）")
    ap.add_argument(
        "--config",
        default=os.path.join(DASHBOARD_DIR, "config.json"),
        help="配置文件路径（默认 dashboard/config.json）",
    )
    ap.add_argument("--host", default=None, help="监听地址（默认读配置，通常 0.0.0.0 以支持局域网访问）")
    ap.add_argument("--port", type=int, default=None, help="监听端口（默认 8080）")
    ap.add_argument("--configs-dir", default=None, help="覆盖模型配置 JSON 目录")
    ap.add_argument("--data-dir", default=None, help="覆盖数据包根目录（含 */meta.json）")
    ap.add_argument("--ckpt-dir", default=None, help="覆盖 checkpoint 与 TensorBoard 根目录")
    ap.add_argument("--logs-dir", default=None, help="覆盖训练日志 *.log 目录")
    ap.add_argument("--results-dir", default=None, help="覆盖 lm-eval 评测结果根目录（results/<模型>/...）")
    ap.add_argument("--experiments-file", default=None, help="覆盖实验记录 JSON 文件路径")
    args = ap.parse_args()

    cfg_path = os.path.abspath(args.config)
    cfg = load_config(cfg_path)
    base_dir = os.path.dirname(cfg_path)

    paths = cfg.setdefault("paths", {})
    if args.configs_dir:
        paths["configs_dir"] = args.configs_dir
    if args.data_dir:
        paths["data_dir"] = args.data_dir
    if args.ckpt_dir:
        paths["ckpt_dir"] = args.ckpt_dir
    if args.logs_dir:
        paths["logs_dir"] = args.logs_dir
    if args.results_dir:
        paths["results_dir"] = args.results_dir
    if args.experiments_file:
        paths["experiments_file"] = args.experiments_file

    host = args.host or cfg.get("host", "0.0.0.0")
    port = args.port or int(cfg.get("port", 8080))
    cfg["host"] = host
    cfg["port"] = port

    ctx = DashboardContext(cfg, base_dir)
    server = ThreadingHTTPServer((host, port), make_handler(ctx))

    print("=" * 62, flush=True)
    print(f"  {cfg.get('title', 'GPT-2 Pretrain Lab')} 已启动", flush=True)
    print(f"  本机访问: http://127.0.0.1:{port}", flush=True)
    for ip in ctx.lan_ips:
        print(f"  局域网访问: http://{ip}:{port}", flush=True)
    print("-" * 62, flush=True)
    print(f"  模型配置目录 : {ctx.configs_dir}", flush=True)
    print(f"  数据包目录   : {ctx.data_dir}", flush=True)
    print(f"  Ckpt / TB    : {ctx.ckpt_dir}", flush=True)
    print(f"  日志目录     : {ctx.logs_dir}", flush=True)
    print(f"  评测结果目录 : {ctx.results_dir}", flush=True)
    print(f"  实验记录文件 : {ctx.experiments_file}", flush=True)
    print("=" * 62, flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n看板服务已停止。", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
