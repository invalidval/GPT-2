# 命令备忘

source /workspace/chenyu/venvs/train/bin/activate

export CUDA_VISIBLE_DEVICES=4,5,6,7

torchrun --nproc-per-node 4 -m gpt2.train


local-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


local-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

local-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


## 训练124M:

```bash
tmux new -s train

source /workspace/chenyu/venvs/train/bin/activate
cd /workspace/chenyu/code/handmake
export CUDA_VISIBLE_DEVICES=<空闲卡的编号,逗号分隔>

torchrun --nproc-per-node 4 -m gpt2.train \
    --config gpt2/configs/gpt2-124m.json \
    --data-dir /workspace/chenyu/code/data/bin-8b \
    --save-ckpt-path /workspace/chenyu/code/ckpts/124m \
    2>&1 | tee train-124m.log

tmux new -s tb
tensorboard --logdir /workspace/chenyu/code/ckpts --port 6006 --host 0.0.0.0
```

## 处理34BT的数据:

```bash
用脚本
```

## 34b(1.7b)训练训练:

```bash
torchrun --nproc-per-node 4 -m gpt2.train \
    --config gpt2/configs/gpt2-1p7b.json \
    --data-dir /workspace/chenyu/code/data/bin-34b-math \
    --save-ckpt-path /workspace/chenyu/code/ckpts/1p7b \
    2>&1 | tee train-1p7b.log
```