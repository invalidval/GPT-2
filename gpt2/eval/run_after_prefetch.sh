#!/usr/bin/env bash
# 评测启动接力:等 prefetch_datasets.py 跑完 → 补充预取 mmlu/hendrycks → 发命令进 tmux 启动评测。
# 用法: nohup bash run_after_prefetch.sh < /dev/null > /workspace/chenyu/logs/eval-gpt2xl/orchestrator.log 2>&1 &
set -euo pipefail

W=/workspace/chenyu/code/handmake
LOG_DIR=/workspace/chenyu/logs/eval-gpt2xl
NETENV="http_proxy=http://httpproxy.glm.ai:3128 https_proxy=http://httpproxy.glm.ai:3128 HF_ENDPOINT=https://hf-mirror.com"

echo "== 等待预取进程结束 =="
while pgrep -f "prefetch_(datasets|mmlu_math)\.py" > /dev/null; do sleep 20; done
echo "== 预取进程结束,检查 64 个补充 config 是否齐全 =="

if [ "$(grep -acE '^\[[0-9]+/64\] OK' "$LOG_DIR/prefetch.log")" -eq 64 ]; then
    echo "== 64 个已全部在缓存,跳过重复预取 =="
else
    cd "$W"
    env $NETENV /root/evalenv-xl/bin/python gpt2/eval/prefetch_mmlu_math.py >> "$LOG_DIR/prefetch.log" 2>&1
fi

echo "== 补充预取成功,等组1结束,再启动组2+3(组1已在跑)=="
while pgrep -f lm_eval > /dev/null; do sleep 30; done
sleep 5
tmux send-keys -t eval "GPU=7 RUN_GROUPS=23 bash $W/gpt2/eval/eval_gpt2xl.sh 2>&1 | tee -a $LOG_DIR/launch.log" Enter
echo "ORCHESTRATOR_DONE"
