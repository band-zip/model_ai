#!/bin/bash
set -e

echo "Running QA inference..."

# 创建输出目录
mkdir -p outputs

# 运行推理脚本
python src/rag_inference.py

echo "Results written to outputs/submission_task1.json"