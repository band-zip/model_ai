#!/bin/bash
# 设置项目根目录为脚本所在目录
ROOT_DIR = $(dirname "$(realpath "$0")")
echo "项目根目录：$ROOT_DIR"

# 激活虚拟环境
source $ROOT_DIR/venv/bin/activate
set -e

echo "Running QA inference..."

# 创建输出目录
mkdir -p outputs

python src/rag_inference.py

echo "Results written to outputs/submission_task1.json"