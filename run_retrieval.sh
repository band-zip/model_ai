#!/bin/bash
# 设置项目根目录为脚本所在目录
ROOT_DIR = $(dirname "$(realpath "$0")")
echo "项目根目录：$ROOT_DIR"

# 激活虚拟环境
source $ROOT_DIR/venv/bin/activate

set -e
echo "Starting retrieval system build..."

# 确保 models 目录存在
mkdir -p models/embeddings
mkdir -p models/chroma_db

python src/build_vectorstore.py

echo "Retrieval system built successfully."