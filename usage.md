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
export CUDA_VISIBLE_DEVICES=0,1,6,7

torchrun --nproc-per-node 4 -m gpt2.train \
    --config gpt2/configs/gpt2-124m.json \
    --data-dir /workspace/chenyu/code/data/bin-8b \
    --save-ckpt-path /workspace/chenyu/code/ckpts/124m \
    --resume /workspace/chenyu/code/ckpts/124m/checkpoint_0.pt

tmux new -s tb
tensorboard --logdir /workspace/chenyu/code/ckpts --port 6006 --host 0.0.0.0
```

## 处理34BT的数据:

```bash
用脚本
```

## 34b(1.7b)训练训练:

```bash
torchrun --nproc-per-node 2 -m gpt2.train \
    --config gpt2/configs/gpt2-1p7b.json \
    --data-dir /workspace/chenyu/code/data/bin-34b-math \
    --save-ckpt-path /workspace/chenyu/code/ckpts/1p7b \
    --resume /workspace/chenyu/code/ckpts/1p7b/checkpoint_20000.pt \
    2>&1 | tee train-1p7b.log
```

44m
```bash
torchrun --nproc-per-node 4 -m gpt2.train \
    --config gpt2/configs/gpt2-44m.json \
    --data-dir /workspace/chenyu/code/data/bin-8b \
    --save-ckpt-path /workspace/chenyu/code/ckpts/44m \
    2>&1 | tee train-44m.log
```

```bash
torchrun --nproc-per-node 4 -m gpt2.train \
    --config gpt2/configs/gpt2-44m.json \
    --data-dir /workspace/chenyu/code/data/bin-8b \
    --save-ckpt-path /workspace/chenyu/code/ckpts/44m \
    2>&1 | tee train-44m.log
```

```bash
python3 -m gpt2.loader.myloader --config gpt2/configs/gpt2-44m.json \
    --ckpt ../ckpts/44m/checkpoint_3999.pt
```

```bash
cd /workspace/chenyu/code/handmake
while true; do
    LATEST=$(ls -t /workspace/chenyu/code/ckpts/1p7b/checkpoint_*.pt | head -1)
    echo "== resuming from $LATEST"
    torchrun --nproc_per_node=4 -m gpt2.train \
        --config gpt2/configs/gpt2-1p7b.json \
        --data-dir --data-dir /workspace/chenyu/code/data/bin-34b-math \
        --save-ckpt-path /workspace/chenyu/code/ckpts/1p7b \
        --resume "$LATEST" && break \
        2>&1 | tee train-1p7b.log
    echo "== crashed, restart in 30s"; sleep 30
done
```


sft

```bash
export HF_ENDPOINT=https://hf-mirror.com
python - <<'EOF'
from huggingface_hub import hf_hub_download
p = hf_hub_download("meta-math/MetaMathQA", "MetaMathQA-395K.json", repo_type="dataset")
print(p)
EOF


python -m gpt2.prepare_data.prepare_sft \
    --input /root/.cache/huggingface/hub/datasets--meta-math--MetaMathQA/snapshots/aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18/MetaMathQA-395K.json \
    --out-dir /workspace/chenyu/code/data/sft-metamath
```

CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
/root/evalenv-xl/bin/python -m gpt2.eval.eval_gsm8k_chat \
    --config gpt2/configs/sft-mix-1p7b.json \
    --ckpt /workspace/chenyu/code/ckpts/1p7b-sft-mix/checkpoint_5699.pt \
    --out results/1p7b-sft-mix/checkpoint_5699/gsm8k_chat_results.json \
    2>&1 | tee eval-sftmix-gsm8k.log


```bash
for combo in "g1s 1 1p7b-sft-mix/checkpoint_5699" "g2s 2 1p7b-sft-mix/checkpoint_5699" "g1b 1 1p7b/checkpoint_64999" "g2b 2 1p7b/checkpoint_64999"; do
  set -- $combo
  echo "===== $1 ====="
  CUDA_VISIBLE_DEVICES=7 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  /root/evalenv-xl/bin/python -m gpt2.eval.eval_ckpt \
      --config gpt2/configs/sft-mix-1p7b.json \
      --ckpt /workspace/chenyu/code/ckpts/$3.pt \
      --group $2 2>&1 | tee eval-$1.log
done
```
