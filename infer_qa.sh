#!/bin/bash
# 设置项目根目录为脚本所在目录
ROOT_DIR=$(dirname "$(realpath "$0")")
echo "项目根目录：$ROOT_DIR"

# 激活虚拟环境（如果存在）
if [ -f "$ROOT_DIR/venv/bin/activate" ]; then
    source "$ROOT_DIR/venv/bin/activate"
    echo "虚拟环境已激活"
fi

set -e

echo "Running QA inference..."

# 创建输出目录
mkdir -p "$ROOT_DIR/outputs"

python "$ROOT_DIR/src/rag_inference.py" --root-dir "$ROOT_DIR"

echo "结果已写入: $ROOT_DIR/outputs/submission_task1.json"