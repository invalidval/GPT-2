#!/bin/bash
# 34B token,数学 22%:bin-34b 的前 27.2B + FineMath-4+ 4.4B + InfiWebMath-4+ 2.4B
set -e
source /workspace/chenyu/venvs/train/bin/activate
cd /workspace/chenyu/code/handmake
export HF_ENDPOINT=https://hf-mirror.com

D=/cloud/text/opendata
W=/workspace/chenyu/code/data

# 1. 清洗 InfiWebMath-4+
python -m gpt2.prepare_data.decontaminate \
    --in-dir $D/finemath/infiwebmath-4plus \
    --out-dir $W/infiwebmath-clean-4plus \
    --workers 24

# 2. 打包。base 是已经分好词的 bin-34b,直接并入,不用再分词
python -m gpt2.prepare_data.prepare_mixture \
    --input base=$W/bin-34b/train.bin:27.2 \
    --input fm4=$W/finemath-clean-4plus:4.4 \
    --input iwm4=$W/infiwebmath-clean-4plus:2.4 \
    --max-tokens 34e9 --val-tokens 1e7 \
    --out-dir $W/bin-34b-math