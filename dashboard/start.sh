#!/usr/bin/env bash
set -euo pipefail

# 放在个人云存储卷中直接运行（例如 /workspace/chenyu/code/handmake/dashboard/start.sh）
# 零第三方依赖：使用系统 python3 即可启动，容器重建后无需重新 pip install。

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

exec "$PYTHON_BIN" "$DIR/server.py" --config "$DIR/config.json" "$@"
