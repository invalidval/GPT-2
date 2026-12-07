#!/usr/bin/env bash
# 评测启动接力:等 prefetch_datasets.py 跑完 → 补充预取 mmlu/hendrycks → 发命令进 tmux 启动评测。
# 用法: nohup bash run_after_prefetch.sh < /dev/null > /workspace/chenyu/logs/eval-gpt2xl/orchestrator.log 2>&1 &
set -euo pipefail

W=/workspace/chenyu/code/handmake
LOG_DIR=/workspace/chenyu/logs/eval-gpt2xl
NETENV="http_proxy=http://httpproxy.glm.ai:3128 https_proxy=http://httpproxy.glm.ai:3128 HF_ENDPOINT=https://hf-mirror.com"

echo "== 等待 prefetch_datasets.py 结束 =="
while pgrep -f prefetch_datasets.py > /dev/null; do sleep 20; done
echo "== v1 预取结束,开始 mmlu/hendrycks 补充 =="

cd "$W"
env $NETENV /root/evalenv-xl/bin/python gpt2/eval/prefetch_mmlu_math.py >> "$LOG_DIR/prefetch.log" 2>&1

echo "== 补充预取成功,启动评测(tmux: eval)=="
tmux send-keys -t eval "GPU=7 bash $W/gpt2/eval/eval_gpt2xl.sh 2>&1 | tee -a $LOG_DIR/launch.log" Enter
echo "ORCHESTRATOR_DONE"
