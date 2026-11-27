#!/bin/bash
# 在挂载盘上创建继承系统环境的虚拟环境
# 用法: bash create_venv.sh [venv路径]
#   默认路径 /workspace/chenyu/venvs/train

set -e
VENV_DIR="${1:-/workspace/chenyu/venvs/train}"

# 1. 创建 venv,关键参数:继承整机已装的所有库
python -m venv --system-site-packages "$VENV_DIR"
source "$VENV_DIR/bin/activate"

# 2. 记录"继承前"的系统环境快照(容器重建后的复现参照)
pip freeze > "$VENV_DIR/system-freeze.txt"

# 3. (可选,默认注释)升级 torch —— 想提速 1.8B 时再打开
# pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu124
# 覆盖安装后,venv 内 import 的是新 torch,系统环境不受影响

echo "venv 就绪: $VENV_DIR"
echo "  激活:  source $VENV_DIR/bin/activate"
echo "  torch: $(python -c 'import torch; print(torch.__version__)')"
echo "  提示:  之后用 venv 内的 torchrun 启动训练"
echo "        $VENV_DIR/bin/torchrun --nproc-per-node 4 train/DDP.py ..."
