#!/bin/bash
# 为 1.7B 模型准备 34B token:已有的 bin-8b(8B)+ 新清洗的 fineweb 100BT(26B)
set -e
source /workspace/chenyu/venvs/train/bin/activate
cd /workspace/chenyu/code/handmake
export HF_ENDPOINT=https://hf-mirror.com

D=/cloud/text/opendata
W=/workspace/chenyu/code/data

# 1. 从 100BT 里挑 80 个文件,清洗
mkdir -p $W/fineweb-100bt-pick
ls $D/fineweb/sample/100BT/*.parquet | head -80 | xargs -I{} ln -sf {} $W/fineweb-100bt-pick/

python -m gpt2.prepare_data.decontaminate \
    --in-dir $W/fineweb-100bt-pick \
    --out-dir $W/fineweb-clean-100bt \
    --workers 64

# 2. 打包:bin-8b 不再分词,直接并入;新清洗的网页分词后补上
python -m gpt2.prepare_data.prepare_mixture \
    --input old=$W/bin-8b/train.bin:8 \
    --input web=$W/fineweb-clean-100bt:26 \
    --max-tokens 34e9 --val-tokens 1e7 \
    --out-dir $W/bin-34b