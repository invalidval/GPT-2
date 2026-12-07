#!/usr/bin/env bash
# 数学组重跑链条(两起都死于 GPU 异常后,改为独占 GPU 7、顺序执行):
#   1) pane 里跑 gpt2-xl 数学组(带 KV cache,较快)
#   2) 等它结束后,nohup 顺序跑自训模型 gsm8k → minerva_math(拆开降低重跑代价)
# CUDA_LAUNCH_BLOCKING=1:再崩时 traceback 会指向真实算子(代价是慢 10-20%)
set -euo pipefail

W=/workspace/chenyu/code/handmake
LOG_DIR=/workspace/chenyu/logs/eval-gpt2xl
CKPT=/dev/shm/checkpoint_28000.pt
PY=/root/evalenv-xl/bin/python
E="CUDA_VISIBLE_DEVICES=7 CUDA_LAUNCH_BLOCKING=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1"

echo "== 1. gpt2-xl 数学组(pane) =="
tmux send-keys -t eval "GPU=7 RUN_GROUPS=3 bash $W/gpt2/eval/eval_gpt2xl.sh 2>&1 | tee -a $LOG_DIR/launch.log" Enter
for _ in $(seq 20); do pgrep -f eval_gpt2xl.sh > /dev/null && break; sleep 15; done
while pgrep -f eval_gpt2xl.sh > /dev/null; do sleep 30; done

echo "== 2. 自训模型:gsm8k =="
cd "$W"
env $E $PY -m gpt2.eval.eval_ckpt --config gpt2/configs/gpt2-1p7b.json --ckpt $CKPT \
    --group 3 --tasks gsm8k >> "$LOG_DIR/1p7b_g3.log" 2>&1 || echo "[警告] gsm8k 失败,继续 minerva"

echo "== 3. 自训模型:minerva_math =="
env $E $PY -m gpt2.eval.eval_ckpt --config gpt2/configs/gpt2-1p7b.json --ckpt $CKPT \
    --group 3 --tasks minerva_math >> "$LOG_DIR/1p7b_g3.log" 2>&1

echo "G3_CHAIN_DONE"
