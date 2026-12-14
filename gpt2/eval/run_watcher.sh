#!/usr/bin/env bash
# 守夜人:等 g3 链条退出后,检查两个数学结果 json,缺哪个补跑哪个(最多三轮)。
# 崩过的教训:GPU 偶发错误会杀掉生成任务,重跑一次往往就好了。
set -uo pipefail   # 故意不用 -e:补跑失败不该杀死守夜人

W=/workspace/chenyu/code/handmake
LOG_DIR=/workspace/chenyu/logs/eval-gpt2xl
RES=$W/results/1p7b/checkpoint_28000
CKPT=/dev/shm/checkpoint_28000.pt
PY=/root/evalenv-xl/bin/python
E="CUDA_VISIBLE_DEVICES=7 CUDA_LAUNCH_BLOCKING=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1"

echo "== 等 g3 链条退出 =="
while pgrep -f run_g3_chain.sh > /dev/null; do sleep 60; done

for round in 1 2 3; do
    miss=0
    if [ ! -f "$RES/group3_gsm8k_results.json" ]; then
        echo "== 第 $round 轮:补跑 gsm8k =="
        cd "$W"
        env $E $PY -m gpt2.eval.eval_ckpt --config gpt2/configs/gpt2-1p7b.json --ckpt $CKPT \
            --group 3 --tasks gsm8k >> "$LOG_DIR/1p7b_g3.log" 2>&1 || miss=1
    fi
    if [ ! -f "$RES/group3_minerva_math_results.json" ]; then
        echo "== 第 $round 轮:补跑 minerva_math =="
        cd "$W"
        env $E $PY -m gpt2.eval.eval_ckpt --config gpt2/configs/gpt2-1p7b.json --ckpt $CKPT \
            --group 3 --tasks minerva_math >> "$LOG_DIR/1p7b_g3.log" 2>&1 || miss=1
    fi
    [ "$miss" -eq 0 ] && { echo "== 全部齐了 =="; break; }
    sleep 120
done
echo "WATCHER_DONE"
