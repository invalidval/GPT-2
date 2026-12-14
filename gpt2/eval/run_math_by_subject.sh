#!/usr/bin/env bash
# MATH 按科目逐个跑、各自落盘:批量整跑三轮都死在 ~3.2 小时(无 traceback,疑似 cgroup
# OOM 或外部 kill),拆开后单科 ~25 分钟,任何一次死亡最多损失一科,循环自动补齐。
set -u
W=/workspace/chenyu/code/handmake
LOG_DIR=/workspace/chenyu/logs/eval-gpt2xl
RES=$W/results/1p7b/checkpoint_36000
CKPT=/dev/shm/checkpoint_36000.pt
PY=/root/evalenv-xl/bin/python
E="CUDA_VISIBLE_DEVICES=7 CUDA_LAUNCH_BLOCKING=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1"
SUBJECTS="minerva_math_algebra minerva_math_counting_and_prob minerva_math_geometry minerva_math_intermediate_algebra minerva_math_num_theory minerva_math_prealgebra minerva_math_precalc"

cd "$W"
for round in $(seq 1 30); do
    miss=0
    for T in $SUBJECTS; do
        [ -f "$RES/group3_${T}_results.json" ] && continue
        echo "== 第 $round 轮:$T 开始 $(date +%H:%M) =="
        env $E $PY -m gpt2.eval.eval_ckpt --config gpt2/configs/gpt2-1p7b.json \
            --ckpt "$CKPT" --group 3 --tasks $T >> "$LOG_DIR/1p7b_checkpoint_36000_g3.log" 2>&1 \
            && echo "== $T 完成 $(date +%H:%M) ==" \
            || { echo "== $T 失败 $(date +%H:%M),稍后重试 =="; miss=1; sleep 120; }
    done
    # 七科全齐则收工
    n=$(ls "$RES" | grep -cE "^group3_minerva_math_.*_results.json$")
    [ "$n" -ge 7 ] && { echo "ALL_7_SUBJECTS_DONE $(date +%H:%M)"; break; }
    sleep 60
done
