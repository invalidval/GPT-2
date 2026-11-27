source /workspace/chenyu/venvs/train/bin/activate

torchrun --nproc-per-node 4 -m gpt2.train