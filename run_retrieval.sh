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

echo "构建向量知识库..."

# 创建必要目录
mkdir -p "$ROOT_DIR/models/chroma_db"
mkdir -p "$ROOT_DIR/models/embeddings"

# 运行向量库构建脚本
python "$ROOT_DIR/src/build_vectorstore.py" --root-dir "$ROOT_DIR"

echo "向量知识库构建完成"