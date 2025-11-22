from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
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
meta_json = data_dir / "dataset.jsonl"

if meta_json.exists():
    with open(meta_json, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                doc_id = str(record.get("id", f"line_{line_num}"))
                meta = {
                    "title": record.get("title", ""),
                    "source_path": record.get("source_path", "")
                }
                metadata_dict[doc_id] = meta
            except json.JSONDecodeError as e:
                print(f"第 {line_num} 行 JSON 解析失败: {e}")
                continue
    print(f"加载元数据: {len(metadata_dict)} 条")
else:
    print("未找到 dataset.jsonl，仅使用文件名作为 doc_id")


# === 2. 加载所有 .txt 文档 ===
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
        content = txt_file.read_text(encoding="utf-8").strip()
        if not content:
            continue
    except Exception as e:
        print(f"读取失败 {txt_file}: {e}")
        continue

    # 构建 metadata
    metadata = {"doc_id": doc_id}  # 必含 doc_id

    # 合并 JSON 元数据（如果存在）
    if doc_id in metadata_dict:
        meta = metadata_dict[doc_id]
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                metadata[k] = v
            else:
                metadata[k] = str(v)  # 转为字符串，兼容 Chroma

    # 创建 Document
    doc = Document(page_content=content, metadata=metadata)
    documents.append(doc)

print(f"共加载 {len(documents)} 份文档")

# 3. 下载 embedding 模型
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


# 5. 构建并持久化向量库
print(f"正在创建向量库并保存到: {chroma_path}")
os.makedirs(chroma_path, exist_ok=True)

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embedding,
    persist_directory=str(chroma_path),
    collection_name="kb_guide"  # 集合名
)

print("向量库构建完成！")