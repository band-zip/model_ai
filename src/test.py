# test_metadata.py
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embedding_model():
    """
    加载 Sentence Embedding 模型。
    模型会自动下载到 models/embeddings/ 目录（由 sentence-transformers 控制）。
    """
    model_name = "damo/nlp_corom_sentence-embedding_english-base"
    model_kwargs = {"device": "cpu"}  # 或 "cuda" 如果有 GPU
    encode_kwargs = {"normalize_embeddings": True}

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        cache_folder="../models/embeddings",  # ← 关键：指定缓存目录
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs,
    )
    return embeddings
vectorstore = Chroma(
    persist_directory="../models/chroma_db",
    embedding_function=get_embedding_model()
)

# 检索一个结果
results = vectorstore.similarity_search("学生证", k=1)
doc = results[0]

print("Content:", doc.page_content[:100])
print("Metadata:", doc.metadata)