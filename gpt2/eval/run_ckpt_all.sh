#!/usr/bin/env bash
# 对指定 checkpoint 顺序跑全部评测,缺哪补哪、失败重试(最多 10 轮),最后聚合 MATH 总分。
# 用法: bash run_ckpt_all.sh /dev/shm/checkpoint_60000.pt   (建议在 tmux 里跑)
set -u
W=/workspace/chenyu/code/handmake
LOG_DIR=/workspace/chenyu/logs/eval-gpt2xl
CKPT=$1
TAG=$(basename "$CKPT" .pt)
RES=$W/results/1p7b/$TAG
PY=/root/evalenv-xl/bin/python
GPU=${GPU:-7}   # 挑空闲卡,如 GPU=0 bash run_ckpt_all.sh ...
E="CUDA_VISIBLE_DEVICES=$GPU CUDA_LAUNCH_BLOCKING=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1"
MATH_TASKS="gsm8k minerva_math_algebra minerva_math_counting_and_prob minerva_math_geometry minerva_math_intermediate_algebra minerva_math_num_theory minerva_math_prealgebra minerva_math_precalc"

cd "$W"
for round in $(seq 1 10); do
    for G in 1 2; do
        [ -f "$RES/group${G}_results.json" ] && continue
        echo "== 第 $round 轮:组$G 开始 $(date +%m-%d_%H:%M) =="
        env $E $PY -m gpt2.eval.eval_ckpt --config gpt2/configs/gpt2-1p7b.json --ckpt "$CKPT" \
            --group $G >> "$LOG_DIR/1p7b_${TAG}_g$G.log" 2>&1 \
            && echo "== 组$G 完成 $(date +%m-%d_%H:%M) ==" \
            || echo "== 组$G 失败,稍后重试 =="
    done
    for T in $MATH_TASKS; do
        [ -f "$RES/group3_${T}_results.json" ] && continue
        echo "== 第 $round 轮:$T 开始 $(date +%m-%d_%H:%M) =="
        env $E $PY -m gpt2.eval.eval_ckpt --config gpt2/configs/gpt2-1p7b.json --ckpt "$CKPT" \
            --group 3 --tasks $T >> "$LOG_DIR/1p7b_${TAG}_g3.log" 2>&1 \
            && echo "== $T 完成 $(date +%m-%d_%H:%M) ==" \
            || { echo "== $T 失败,稍后重试 =="; sleep 120; }
    done
    n=$(ls "$RES" 2>/dev/null | grep -cE "^group3_(gsm8k|minerva_math_)")
    if [ "$n" -ge 8 ] && [ -f "$RES/group1_results.json" ] && [ -f "$RES/group2_results.json" ]; then
        echo "== 聚合 MATH 总分 =="
        $PY $W/gpt2/eval/aggregate_math.py "$RES" >> "$LOG_DIR/1p7b_${TAG}_g3.log" 2>&1
        echo "ALL_DONE $(date +%m-%d_%H:%M)"
        break
    fi
    sleep 60
done
