"""从 hf-mirror 拉一个模型仓库到本地目录(断点续传,失败退避重试)。

用法(走代理 + 镜像):
  http_proxy=... https_proxy=... HF_ENDPOINT=https://hf-mirror.com \
      /root/evalenv-xl/bin/python gpt2/eval/download_model.py Qwen/Qwen2.5-3B \
      /workspace/chenyu/code/handmake/weight/qwen2.5-3b
"""
import sys
import time

from huggingface_hub import snapshot_download

repo, out = sys.argv[1], sys.argv[2]
for attempt in range(1, 11):
    try:
        path = snapshot_download(repo_id=repo, local_dir=out)
        print("DONE", path, flush=True)
        sys.exit(0)
    except Exception as e:
        print(f"retry{attempt}: {str(e)[:160]}", flush=True)
        time.sleep(60)
print("FAILED", flush=True)
sys.exit(1)
