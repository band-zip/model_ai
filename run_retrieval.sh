#!/bin/bash
set -e

echo "Starting retrieval system build..."

# 确保 models 目录存在
mkdir -p models/embeddings
mkdir -p models/chroma_db

# 运行构建脚本
python src/build_vectorstore.py

echo "Retrieval system built successfully."