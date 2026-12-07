#!/usr/bin/env bash
# 收尾接力:等 hails/mmlu_no_train 预取结束 → gpt2-xl 组2+3 → 自训模型组2+3。
# 用法: nohup bash run_remaining.sh < /dev/null >> /workspace/chenyu/logs/eval-gpt2xl/chain.log 2>&1 &
set -euo pipefail

W=/workspace/chenyu/code/handmake
LOG_DIR=/workspace/chenyu/logs/eval-gpt2xl
CKPT=/dev/shm/checkpoint_28000.pt
ENV1="CUDA_VISIBLE_DEVICES=7 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1"

echo "== 等待 mmlu(hails) 预取结束 =="
while pgrep -f prefetch_mmlu_math.py > /dev/null; do sleep 30; done
# 预取脚本最后会打"完成,失败 N 个";非 0 说明有 config 没拉到,停在这里等人工处理
tail -5 "$LOG_DIR/prefetch.log" | grep -a "完成,失败 0 个" || { echo "[错误] 预取有失败项,不启动后续评测"; exit 1; }

echo "== 启动 gpt2-xl 组2+3 =="
tmux send-keys -t eval "GPU=7 RUN_GROUPS=23 bash $W/gpt2/eval/eval_gpt2xl.sh 2>&1 | tee -a $LOG_DIR/launch.log" Enter
# 等脚本进程出现(最多 5 分钟),再等它跑完
for _ in $(seq 20); do pgrep -f eval_gpt2xl.sh > /dev/null && break; sleep 15; done
while pgrep -f eval_gpt2xl.sh > /dev/null; do sleep 30; done

echo "== 启动自训模型组2(组3数学已单独在后台跑,不重复) =="
tmux send-keys -t eval "$ENV1 /root/evalenv-xl/bin/python -m gpt2.eval.eval_ckpt --config gpt2/configs/gpt2-1p7b.json --ckpt $CKPT --group 2 2>&1 | tee -a $LOG_DIR/1p7b_g2.log" Enter

echo "CHAIN_DONE"
