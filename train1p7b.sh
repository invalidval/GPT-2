#!/bin/bash
# 崩溃自动从最新 checkpoint 复活的训练循环
while true; do
    LATEST=$(ls -t /workspace/chenyu/code/ckpts/1p7b/checkpoint_*.pt | head -1)
    echo "== resuming from $LATEST"
    torchrun --nproc_per_node=4 -m gpt2.train \
        --config gpt2/configs/gpt2-1p7b.json \
        --data-dir /workspace/chenyu/code/data/bin-34b-math \
        --save-ckpt-path /workspace/chenyu/code/ckpts/1p7b \
        --resume "$LATEST" 2>&1 | tee -a train-1p7b.log
    # PIPESTATUS[0] = 管道里第一个命令(torchrun)的退出码; tee 的不算数
    if [ "${PIPESTATUS[0]}" -eq 0 ]; then
        echo "== 训练正常完成"
        break
    fi
    echo "== 崩溃, 30 秒后自动重启" | tee -a train-1p7b.log
    sleep 30
done