# view_chroma_data.py

from langchain_chroma import Chroma
from langchain_community.embeddings import ModelScopeEmbeddings
import sys
from pathlib import Path
import chromadb
from chromadb.config import Settings


# --- 1. 配置路径 (与您的 main.py 和 build_vectorstore.py 保持一致) ---
# 假设此脚本与 main.py 在同一目录或结构相似
current_script_path = Path(__file__).resolve()
# 尝试向上两级找到 base_dir
base_dir = current_script_path.parent.parent
sys.path.append(str(base_dir))
from configs import system_config

chroma_path = system_config.CHROMA_PATH
embeddings_cache = system_config.EMBEDDINGS_CACHE
model_local_path = system_config.resolve_embedding_model_dir(embeddings_cache) or (
    embeddings_cache / system_config.EMBEDDING_MODEL_DIRNAME
)

print(f"--- 配置路径 ---")
print(f"基础目录: {base_dir}")
print(f"Chroma 持久化路径: {chroma_path}")
print(f"Embedding 模型路径: {model_local_path}")
print(f"Embedding 模型是否存在: {model_local_path.exists()}")
print(f"Chroma 目录是否存在: {chroma_path.exists()}")
print("-" * 20)

# --- 2. 初始化 Embedding 模型 ---
if not model_local_path.exists():
    print("错误: Embedding 模型路径不存在。请先运行 build_vectorstore.py 或确保模型已下载。")
    sys.exit(1)

embedding_function = ModelScopeEmbeddings(model_id=str(model_local_path))

# --- 3. 连接到 Chroma 数据库并查看 Collections ---
try:
    # 尝试连接客户端以列出所有 collections
    client_persistent = Chroma(
        client_settings=chromadb.config.Settings(
            persist_directory=str(chroma_path),
        ),
        embedding_function=embedding_function,
        collection_name="temp_for_client" # 临时名称，用于获取客户端
    )._client

    collections = client_persistent.list_collections()
    print(f"\n--- 数据库中存在的 Collections ---")
    if not collections:
        print("  无 collections")
    else:
        for col in collections:
            print(f"  - Collection Name: {col.name}, ID: {col.id}")

    print("-" * 20)

    # --- 4. 查看每个已知的 Collection 的内容 ---
    known_collections = ["kb_guide", "user_facts", "conversation_history"]

    for collection_name in known_collections:
        print(f"\n--- 查看 Collection: '{collection_name}' ---")
        try:
            # 尝试连接到特定 collection
            vectorstore = Chroma(
                persist_directory=str(chroma_path),
                embedding_function=embedding_function,
                collection_name=collection_name
            )

            # 获取 Collection 信息
            collection_info = vectorstore._collection.count()
            print(f"  文档总数: {collection_info}")

            if collection_info > 0:
                # 获取所有文档和元数据 (限制数量以避免输出过多)
                sample_docs = vectorstore.get(limit=5) # 获取前5个文档作为示例
                print(f"  示例文档 (前{min(5, collection_info)}个):")
                for i, (doc_content, metadata) in enumerate(zip(sample_docs['documents'], sample_docs['metadatas'])):
                    print(f"    [{i+1}] Doc ID (部分): {metadata.get('doc_id', 'N/A')[:10] if metadata.get('doc_id') else 'N/A'}") # 如果是 kb_guide
                    print(f"          内容预览: {doc_content[:100]}...") # 打印前100个字符
                    print(f"          元数据: {metadata}")
                    print(f"          ---")
            else:
                print(f"  该 Collection 为空。")

        except Exception as e:
            print(f"  访问 collection '{collection_name}' 时出错: {e}")
            print(f"  可能原因: Collection 不存在，或连接/认证失败。")

    print("-" * 20)

except Exception as e:
    print(f"连接到 Chroma 数据库客户端时出错: {e}")
    print("请确保 chroma_path 指向正确的持久化目录，并且该目录包含有效的 Chroma 数据。")
