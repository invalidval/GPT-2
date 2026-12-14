#!/usr/bin/env bash
# Qwen2.5-3B 对照评测接力:等权重下载完 → 等 36000 评测链条退出 → GPU7 上顺序跑三组。
# 复用 eval_gpt2xl.sh(全部配置走环境变量覆盖),同一套任务/few-shot/种子,结果落 results/qwen2.5-3b/。
# 用法: nohup bash run_qwen_after.sh < /dev/null > /workspace/chenyu/logs/eval-gpt2xl/qwen_chain.log 2>&1 &
set -uo pipefail

W=/workspace/chenyu/code/handmake
LOG_DIR=/workspace/chenyu/logs/eval-gpt2xl
QD=$W/weight/qwen2.5-3b

echo "== 等待权重下载完成 =="
while pgrep -f "evalenv-xl/bin/python.*download_model" > /dev/null; do sleep 60; done
[ -f "$QD/config.json" ] && ls "$QD"/*.safetensors > /dev/null 2>&1 \
    || { echo "[错误] 权重不完整,中止"; exit 1; }

echo "== 等待 36000 评测链条退出 =="
while pgrep -f "^bash .*run_ckpt_all.sh" > /dev/null; do sleep 60; done

for G in 1 2 3; do
    echo "== Qwen2.5-3B 组$G 开始 $(date +%H:%M) =="
    GPU=7 RUN_GROUPS=$G WEIGHT_DIR=$QD TOKENIZER=$QD RESULTS_DIR=$W/results/qwen2.5-3b \
        bash $W/gpt2/eval/eval_gpt2xl.sh >> "$LOG_DIR/qwen25_3b.log" 2>&1 \
        || echo "[警告] 组$G 失败,继续下一组"
done
echo "QWEN_DONE $(date +%H:%M)"
