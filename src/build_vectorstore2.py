from langchain_chroma import Chroma
from langchain_core.documents import Document
from modelscope.hub.snapshot_download import snapshot_download
from pathlib import Path
import os, random, numpy as np, torch, sys, argparse, re


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(42)


def semantic_split_by_headers_with_spans(full_text):
    """
    返回 (title, chunk_text, start, end) 列表，精确计算每个块在原文中的位置。
    """
    # Step 1: 标记分隔位置
    marked_text = full_text
    # 我们不插入标记，而是找所有 split 点的位置
    split_points = []

    # 找所有“大盘X”出现的起始位置（行首）
    for match in re.finditer(r'(?m)^(大盘[一二三四五六七八九十])(?:\s|$)', full_text):
        split_points.append(match.start())
    
    # 找所有趋势/品类标题位置
    trend_pattern = r'(?m)^([中西]?式?[快餐正餐休闲料理]|轻餐厅|产业趋势|产业链趋势|经营趋势|食材趋势|味型趋势|市场趋势|营销趋势|商圈趋势|品牌趋势|国际化趋势)：'
    for match in re.finditer(trend_pattern, full_text):
        split_points.append(match.start())
    
    # 去重并排序
    split_points = sorted(set(split_points))
    
    # 如果没有找到任何标题，返回整个文本
    if not split_points:
        return [("全文", full_text, 0, len(full_text))]
    
    # 确保从开头开始
    if split_points[0] != 0:
        split_points = [0] + split_points
    
    chunks = []
    for i in range(len(split_points)):
        start = split_points[i]
        end = split_points[i + 1] if i + 1 < len(split_points) else len(full_text)
        chunk_text = full_text[start:end].strip()
        if not chunk_text:
            continue
        
        # 提取标题（第一行）
        first_line = chunk_text.split('\n', 1)[0].strip()
        title = first_line
        
        # 清理“大盘X”标题
        if re.match(r'^大盘[一二三四五六七八九十](?:\s|$)', title):
            title = re.match(r'^(大盘[一二三四五六七八九十])', title).group(1)
        
        chunks.append((title, chunk_text, start, end))
    
    return chunks

parser = argparse.ArgumentParser(description='仅处理 test.txt 构建向量库')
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
test_file = base_dir / "data" / "test.txt"
embeddings_cache = base_dir / "models" / "embeddings"
chroma_path = base_dir / "models" / "chroma_db"

# 1. 加载 test.txt
print(f"正在加载 {test_file} ...")
if not test_file.exists():
    raise FileNotFoundError(f"未找到 test.txt 文件: {test_file}")

try:
    content = test_file.read_text(encoding="utf-8")
except Exception as e:
    raise RuntimeError(f"读取 test.txt 失败: {e}")

print(f"文件长度: {len(content)} 字符")

# 替换从“# 2. 语义分块”开始的代码
print("正在执行语义分块...")
chunks_with_span = semantic_split_by_headers_with_spans(content)
documents = []

for title, chunk_text, start_pos, end_pos in chunks_with_span:
    doc = Document(
        page_content=chunk_text,
        metadata={
            "doc_id": "test",
            "section_title": title,
            "start_index": start_pos,
            "end_index": end_pos
        }
    )
    documents.append(doc)

print(f"语义分块完成，共生成 {len(documents)} 个文档块")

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

from langchain_community.embeddings import ModelScopeEmbeddings
embedding = ModelScopeEmbeddings(model_id=model_dir)

# 4. 调试输出前3个 chunk
for i, doc in enumerate(documents[:3]):
    print(f"\n[DEBUG] Chunk {i + 1}:")
    print(f"  Title: {doc.metadata['section_title']}")
    print(f"  Preview: {doc.page_content[:100].strip()}...")
    print(f"  Span: [{doc.metadata['start_index']}, {doc.metadata['end_index']}]")

# 5. 构建 Chroma 向量库
print(f"\n正在构建向量库并保存到: {chroma_path}")
os.makedirs(chroma_path, exist_ok=True)

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embedding,
    persist_directory=str(chroma_path),
    collection_name="test_kb"
)

print("✅ 向量库构建完成！")