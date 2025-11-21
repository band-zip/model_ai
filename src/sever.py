from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from modelscope.hub.snapshot_download import snapshot_download
from pathlib import Path

import os
import random
import numpy as np
import torch

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(42) 

# === 配置路径 ===
# 确保文件结构正确：server.py 和 src/ 应该在同一个父目录下
base_dir = Path(__file__).resolve().parent.parent 
embeddings_cache = base_dir / "models/embeddings"
chroma_path = base_dir / "models/chroma_db"

# 1. 确保 embedding 模型已下载
if not (embeddings_cache / "damo/nlp_corom_sentence-embedding_english-base").exists():
    print("首次运行，正在下载 embedding 模型...")
    snapshot_download(
        'damo/nlp_corom_sentence-embedding_english-base',
        revision='v1.0.0',
        cache_dir=str(embeddings_cache)
    )

# 2. 加载 embedding（从本地）
model_dir = embeddings_cache / "damo/nlp_corom_sentence-embedding_english-base"
embedding = HuggingFaceEmbeddings(
    model_name=str(model_dir),
    encode_kwargs={'normalize_embeddings': True}
)

# 3. 加载已存在的向量库
print("正在加载向量库...")
if not (chroma_path / "chroma.sqlite3").exists():
    # 注意：如果路径不对，这里会抛出错误
    print(f"向量库不存在于路径: {chroma_path}") 
    raise FileNotFoundError(f"向量库不存在！请先运行: python src/build_vectorstore.py")

vectorstore = Chroma(
    persist_directory=str(chroma_path),
    embedding_function=embedding
)
retriever = vectorstore.as_retriever()

# 4. 初始化 LLM
# ❗ 确保 Ollama 正在运行且模型可用 (qwen3-vl:8b)
print("正在初始化 Ollama LLM...")
llm = OllamaLLM(model="qwen3-vl:8b", temperature=0)

# 5. 定义提示模板
prompt_template = """你是一个教务处的助理。请根据以下检索到的上下文回答问题。
你先说明用户的核心意图，再说明答案。
如果不知道，请说“我不知道”。不要编造答案。

上下文:
{context}

问题: {question}
"""
prompt = ChatPromptTemplate.from_template(prompt_template)

# 6. 构建 RAG 链 (全局变量)
def format_docs(docs):
    return "\n\n".join([d.page_content for d in docs])

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# === 核心调用函数：供 FastAPI 导入 ===
def get_rag_response(question: str) -> str:
    """
    运行全局构建的 RAG 链并返回最终的答案字符串。
    """
    try:
        # 使用 invoke() 方法进行同步调用
        response = rag_chain.invoke(question)
        return response
    except Exception as e:
        print(f"RAG Chain 执行失败: {e}")
        return f"RAG 链执行失败，请检查 Ollama 或向量库连接: {str(e)}"

# 7. 执行问答（测试用）
if __name__ == "__main__":
    question = "我的学生证丢了，如何补办？"
    
    print("\n[RAG 测试启动]")
    print("问题:", question)
    
    # 使用新定义的函数进行测试
    answer = get_rag_response(question)
    print("回答:", answer)
    print("\n")
    
    # 打印参考来源
    print("参考来源:")
    source_docs = retriever.invoke(question)
    for i, doc in enumerate(source_docs[:2]):
        print(f"\n来源 {i+1}:")
        print(doc.page_content[:200] + "...")