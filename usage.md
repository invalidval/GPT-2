source /workspace/chenyu/venvs/train/bin/activate

export CUDA_VISIBLE_DEVICES=4,5,6,7

torchrun --nproc-per-node 4 -m gpt2.train


local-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


local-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

local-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


训练124M:

```bash
tmux new -s train

source /workspace/chenyu/venvs/train/bin/activate
cd /workspace/chenyu/code/handmake
export CUDA_VISIBLE_DEVICES=<空闲卡的编号,逗号分隔>

torchrun --nproc-per-node 4 -m gpt2.train \
    --config gpt2/configs/gpt2-124m.json \
    --data-dir /workspace/chenyu/code/data/bin-8b \
    --save-ckpt-path /workspace/chenyu/code/ckpts/124m \
    2>&1 | tee train.log

tmux new -s tb
tensorboard --logdir /workspace/chenyu/code/ckpts --port 6006 --host 0.0.0.0
```

处理34BT的数据:

```bash
set -e
source /workspace/chenyu/venvs/train/bin/activate
cd /workspace/chenyu/code/handmake
export HF_ENDPOINT=https://hf-mirror.com

D=/cloud/text/opendata
W=/workspace/chenyu/code/data

# 1. 用软链接挑出前 80 个文件
mkdir -p $W/fineweb-100bt-pick
ls $D/fineweb/sample/100BT/*.parquet | head -80 | xargs -I{} ln -sf {} $W/fineweb-100bt-pick/

python -m gpt2.prepare_data.decontaminate \
    --in-dir $W/fineweb-100bt-pick \
    --out-dir $W/fineweb-clean-100bt \
    --workers 64

# 2. 打包成 34B。两个来源都是网页,份额按文件数给(15 和 80),这样两边会差不多同时用完
python -m gpt2.prepare_data.prepare_mixture \
    --input web10=$W/fineweb-clean-10bt:15 \
    --input web100=$W/fineweb-clean-100bt:80 \
    --max-tokens 34e9 --val-tokens 1e7 \
    --out-dir $W/bin-34b-web
```