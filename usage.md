source /workspace/chenyu/venvs/train/bin/activate

export CUDA_VISIBLE_DEVICES=4,5,6,7

torchrun --nproc-per-node 4 -m gpt2.train