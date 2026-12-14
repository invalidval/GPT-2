#!/usr/bin/env bash
# 补齐 24k/26k 的组2(组1用户已自跑,28k全齐),完成后恢复千问对照链条。
# 千问链条被暂停过,避免 GPU7 上两个评测叠车;下载进程不受影响,继续在后台爬。
set -uo pipefail

W=/workspace/chenyu/code/handmake
LOG_DIR=/workspace/chenyu/logs/eval-gpt2xl
PY=/root/evalenv-xl/bin/python
E="CUDA_VISIBLE_DEVICES=7 CUDA_LAUNCH_BLOCKING=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1"

echo "== 拷贝 24k/26k 到 /dev/shm =="
for C in 24000 26000; do
    if [ ! -f /dev/shm/checkpoint_$C.pt ]; then
        cp /workspace/chenyu/code/ckpts/1p7b/backup/checkpoint_$C.pt /dev/shm/checkpoint_$C.pt
    fi
done

for C in 24000 26000; do
    if [ ! -f $W/results/1p7b/checkpoint_$C/group2_results.json ]; then
        echo "== $C 组2 开始 $(date +%H:%M) =="
        cd "$W"
        env $E $PY -m gpt2.eval.eval_ckpt --config gpt2/configs/gpt2-1p7b.json \
            --ckpt /dev/shm/checkpoint_$C.pt --group 2 >> "$LOG_DIR/1p7b_checkpoint_${C}_g2.log" 2>&1 \
            || echo "[警告] $C 组2 失败"
    fi
done

echo "== 恢复千问链条 $(date +%H:%M) =="
nohup bash $W/gpt2/eval/run_qwen_after.sh < /dev/null >> "$LOG_DIR/qwen_chain.log" 2>&1 &
echo "FILL_G2_DONE"
