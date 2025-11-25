from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter # 导入切分器
from langchain_chroma import Chroma
from langchain_core.documents import Document
from modelscope.hub.snapshot_download import snapshot_download
from pathlib import Path
from langchain_community.embeddings import ModelScopeEmbeddings
import os, random, numpy as np, torch, json, sys, argparse


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(42)  # 固定种子

parser = argparse.ArgumentParser(description='校园问答系统')
parser.add_argument('--root-dir', type=str, help='项目根目录路径')
args = parser.parse_args()
# 配置路径
if args.root_dir:
    project_root = Path(args.root_dir).resolve()
    
else:
    current_script_path = Path(__file__).resolve()
    project_root = current_script_path.parent.parent

sys.path.append(str(project_root))

base_dir = project_root
data_dir = base_dir / "data" / "basedata"
embeddings_cache = base_dir / "models" / "embeddings"
chroma_path = base_dir / "models" / "chroma_db"

# 1. 加载文档
print("正在加载原始文档...")
metadata_dict = {}

# === 2. 加载所有 .txt 文档 并记录位置信息 ===
documents = []
txt_files = sorted(
    data_dir.glob("*.txt"),
    key=lambda x: int(x.stem) if x.stem.isdigit() else 999999
)

for txt_file in txt_files:
    doc_id = txt_file.stem
    if not doc_id.isdigit():
        continue  # 跳过非数字命名文件

    try:
        content = txt_file.read_text(encoding="utf-8")
        # 注意：这里我们获取的是原始文件的完整内容
        original_start_index = 0 # 整个文件的起始索引是0
        original_end_index = len(content) # 整个文件的结束索引是内容长度
        # 为了后续可能的切分，我们先创建一个包含完整内容的 Document
        # 并记录其在原始文件中的位置
        original_document = Document(
            page_content=content,
            metadata={
                "doc_id": doc_id,
                "original_start_index": original_start_index,
                "original_end_index": original_end_index
            }
        )
        documents.append(original_document)

    except Exception as e:
        print(f"读取失败 {txt_file}: {e}")
        continue

print(f"共加载 {len(documents)} 份原始文档")

# --- 3. 文档切分 (如果需要) ---
USE_SPLITTER = True # 设置为 False 如果不需要切分
if USE_SPLITTER:
    print("正在切分文档...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, 
        chunk_overlap=200, # 块之间的重叠字符数
        separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""], # 切分符优先级
        keep_separator=True # 保留切分符
    )
    split_documents = []
    for doc in documents:
        # 获取原始内容和元数据
        original_content = doc.page_content
        original_metadata = doc.metadata.copy() # 复制元数据

        # 切分内容
        split_texts = text_splitter.split_text(original_content)
        # 计算每个切分块在原始内容中的位置
        current_pos = 0
        for i, split_text in enumerate(split_texts):
            # 计算当前块在原始内容中的起始和结束位置
            start_pos_in_original = original_content.find(split_text, current_pos)
            if start_pos_in_original == -1:
                print(f"警告：在原始文档 {original_metadata['doc_id']} 中找不到切分块 {i} 的内容。")
                continue
            end_pos_in_original = start_pos_in_original + len(split_text)

            # 创建新的 Document 对象，包含位置信息
            new_metadata = original_metadata.copy()
            new_metadata["start_index"] = start_pos_in_original
            new_metadata["end_index"] = end_pos_in_original
            # 可选：添加块序号
            new_metadata["chunk_index"] = i

            new_doc = Document(page_content=split_text, metadata=new_metadata)
            split_documents.append(new_doc)
            current_pos = end_pos_in_original # 更新当前位置，用于下一个块的查找

    documents = split_documents # 用切分后的文档列表替换原来的
    print(f"切分后共有 {len(documents)} 个文档块")

# --- 4. 合并 JSON 元数据 ---
# 在切分后或切分前（取决于 USE_SPLITTER），合并 JSON 元数据
final_documents = []
for doc in documents:
    doc_id = doc.metadata["doc_id"]
    new_metadata = {"doc_id": doc_id} # 初始化元数据

    # 合并 JSON 元数据（如果存在）
    if doc_id in metadata_dict:
        meta = metadata_dict[doc_id]
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                new_metadata[k] = v
            else:
                new_metadata[k] = str(v)  # 转为字符串，兼容 Chroma

    # 合并位置信息（来自原始或切分后的文档）
    # start_index 和 end_index 已经在切分逻辑中添加到 metadata
    # 或者如果 USE_SPLITTER=False，原始的 original_start_index 和 original_end_index 也在 metadata 中
    # 我们统一使用 start_index 和 end_index 作为 citation 的 span
    if "start_index" in doc.metadata and "end_index" in doc.metadata:
        new_metadata["start_index"] = doc.metadata["start_index"]
        new_metadata["end_index"] = doc.metadata["end_index"]
    elif "original_start_index" in doc.metadata and "original_end_index" in doc.metadata:
        # 如果没有切分，使用原始位置
        new_metadata["start_index"] = doc.metadata["original_start_index"]
        new_metadata["end_index"] = doc.metadata["original_end_index"]

    # 创建最终的 Document
    final_doc = Document(page_content=doc.page_content, metadata=new_metadata)
    final_documents.append(final_doc)

documents = final_documents
print(f"最终处理后的文档数量: {len(documents)}")

# 5. 下载 embedding 模型
os.makedirs(embeddings_cache, exist_ok=True)
print("检查并下载 embedding 模型...")
model_id = "damo/nlp_gte_sentence-embedding_chinese-base"
model_local_path = embeddings_cache / "damo" / "nlp_gte_sentence-embedding_chinese-base"

if not model_local_path.exists():
    model_dir = snapshot_download(
        model_id,
        revision="v1.0.0",
        cache_dir=str(embeddings_cache)
    )
else:
    model_dir = str(model_local_path)

# 初始化
embedding = ModelScopeEmbeddings(model_id=model_dir)


for i, doc in enumerate(documents[:5]): # 打印前5个文档的元数据
    content_len = len(doc.page_content)
    start_idx = doc.metadata.get("start_index", "N/A")
    end_idx = doc.metadata.get("end_index", "N/A")
    doc_id = doc.metadata.get("doc_id", "unknown")
    print(f"  [DEBUG_BUILD] Doc[{i}] ID: {doc_id}, Content Len: {content_len}, Metadata Span: [{start_idx}, {end_idx}]")
    print(f"             Content Preview: {doc.page_content[:100]}...")


# 6. 构建并持久化向量库
print(f"正在创建向量库并保存到: {chroma_path}")
os.makedirs(chroma_path, exist_ok=True)

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embedding,
    persist_directory=str(chroma_path),
    collection_name="kb_guide"  # 集合名
)

print("向量库构建完成！")

