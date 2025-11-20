from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from modelscope.hub.snapshot_download import snapshot_download
from pathlib import Path

import os
import random
import numpy as np
import torch
import re

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(42)  # 固定种子


# === 配置路径 ===
base_dir = Path(__file__).resolve().parent.parent
original_file = base_dir / "data/guidelines.txt"
embeddings_cache = base_dir / "models/embeddings"
chroma_path = base_dir / "models/chroma_db"

# 1. 加载文档
print("正在加载原始文档...")
loader = TextLoader(original_file, encoding="utf-8")
docs = loader.load()

# 2. 分块
print("正在分块...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, 
    chunk_overlap=50,
    add_start_index=True,
)

splits = text_splitter.split_documents(docs)

for i, doc in enumerate(splits):
    doc.metadata.clear()  # ← 清除可能残留的旧 metadata
    doc.metadata["doc_id"] = f"kb_{i:03d}"

# 3. 下载 embedding 模型
os.makedirs(embeddings_cache, exist_ok=True)
print("检查并下载 embedding 模型...")
model_dir = snapshot_download(
    'damo/nlp_corom_sentence-embedding_english-base',
    revision='v1.0.0',
    cache_dir=str(embeddings_cache)
)

# 4. 创建 embedding
embedding = HuggingFaceEmbeddings(
    model_name=str(model_dir),
    encode_kwargs={'normalize_embeddings': True}
)

# 5. 构建并持久化向量库
print(f"正在创建向量库并保存到: {chroma_path}")
os.makedirs(chroma_path, exist_ok=True)
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embedding,
    persist_directory=str(chroma_path)
)

print("向量库构建完成！")