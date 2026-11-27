#!/bin/bash
# 在挂载盘上创建继承系统环境的虚拟环境
# 用法: bash create_venv.sh [venv路径]
#   默认路径 /workspace/chenyu/venvs/train

set -e
VENV_DIR="${1:-/workspace/chenyu/venvs/train}"

echo "[1/3] 创建 venv(继承系统全部库,pip 由 ensurepip 离线装入)..."
rm -rf "$VENV_DIR"
python -m venv --system-site-packages "$VENV_DIR"

echo "[2/3] 激活并确认..."
source "$VENV_DIR/bin/activate"
echo "      python = $(which python)"
echo "      pip    = $(pip --version)"

echo "[3/3] 记录系统环境快照..."
pip freeze > "$VENV_DIR/system-freeze.txt"

echo ""
echo "venv 就绪: $VENV_DIR"
echo "  torch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo '未装')"
echo "  激活: source $VENV_DIR/bin/activate"
