#!/usr/bin/env bash
# 36000 数学组持久补齐:上一轮链条被外部 kill(无 traceback 整组消失)。
# 挂在 tmux 里跑(经验:tmux 里的进程没被扫过),缺哪个 json 补哪个,最多 20 轮。
set -u
W=/workspace/chenyu/code/handmake
LOG_DIR=/workspace/chenyu/logs/eval-gpt2xl
RES=$W/results/1p7b/checkpoint_36000
CKPT=/dev/shm/checkpoint_36000.pt
PY=/root/evalenv-xl/bin/python
E="CUDA_VISIBLE_DEVICES=7 CUDA_LAUNCH_BLOCKING=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1"

cd "$W"
for round in $(seq 1 20); do
    for T in gsm8k minerva_math; do
        [ -f "$RES/group3_${T}_results.json" ] && continue
        echo "== 第 $round 轮:$T 开始 $(date +%H:%M) =="
        env $E $PY -m gpt2.eval.eval_ckpt --config gpt2/configs/gpt2-1p7b.json \
            --ckpt "$CKPT" --group 3 --tasks $T >> "$LOG_DIR/1p7b_checkpoint_36000_g3.log" 2>&1 \
            && echo "== $T 完成 $(date +%H:%M) ==" \
            || echo "== $T 失败,稍后重试 =="
    done
    if [ -f "$RES/group3_gsm8k_results.json" ] && [ -f "$RES/group3_minerva_math_results.json" ]; then
        echo "ALL_DONE $(date +%H:%M)"
        break
    fi
    sleep 300
done
