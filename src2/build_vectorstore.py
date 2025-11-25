from langchain_chroma import Chroma
from langchain_core.documents import Document
from modelscope.hub.snapshot_download import snapshot_download
from pathlib import Path
import os, random, numpy as np, torch, sys, argparse, re
from langchain_text_splitters import RecursiveCharacterTextSplitter


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(42)

def semantic_split_by_headers_with_spans(full_text: str, 
                                        max_chunk_size: int = 1024,
                                        chunk_overlap: int = 64) -> list:
    """
    语义分块主函数，先按标题分割，再对每个块内部用 RecursiveSplitter 细分。
    返回 Document 对象列表。
    """
    # 1. 定义所有标题模式
    header_patterns = [
        # 主章节标题 (01 中国餐饮大盘概览)
        r'^(0[123]\s+.*?)(?:\n|$)',
        # 大盘标题 (大盘一)
        r'^(大盘[一二三四五六七八九十])(?:\s|$)',
        # 品类标题 (中式快餐：)
        r'^([中西]?式?[快餐正餐休闲料理]|轻餐厅|火锅)：',
        # 趋势标题 (产业趋势：)
        r'^(产业|产业链|经营|食材|味型|市场|营销|商圈|品牌|国际化)趋势：',
        # 图表标题 (近3年...变化趋势)
        r'^(近\d+年.*?变化趋势)(?:\n|$)',
        # 其他可能的章节标题 (如 "2024年中式餐饮领跑增长...")
        r'^(20\d{2}年.*?)(?:\n|$)',
        # 其他可能的标题模式（可继续添加）
        # r'^([A-Z][a-z].*?)(?:\n|$)', # 英文标题（如果有的话）
    ]

    compiled_patterns = [re.compile(p, re.MULTILINE) for p in header_patterns]
    
    # 2. 找到所有分割点
    split_points = set()
    for pattern in compiled_patterns:
        for match in pattern.finditer(full_text):
            split_points.add(match.start())
    
    split_points = sorted(split_points)
    
    # 3. 如果没有找到标题，返回整个文本作为一个块
    if not split_points:
        split_points = [0, len(full_text)]
    else:
        # 确保从开头开始
        if split_points[0] != 0:
            split_points = [0] + split_points
        # 确保到结尾结束
        if split_points[-1] != len(full_text):
            split_points.append(len(full_text))

    # 4. 生成语义块
    semantic_chunks = []
    for i in range(len(split_points) - 1):
        start = split_points[i]
        end = split_points[i + 1]
        chunk_text = full_text[start:end].strip()
        if not chunk_text:
            continue
        
        # 提取标题（第一行）
        first_line = chunk_text.split('\n', 1)[0].strip()
        title = first_line
        
        # 清理标题（可选，根据需要保留或去除模式）
        for pattern in compiled_patterns:
            match = pattern.match(title)
            if match:
                title = match.group(1).strip()
                break
        
        semantic_chunks.append((title, chunk_text, start, end))
    
    # 5. 初始化 RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""]
    )
    
    # 6. 对每个语义块进行二次切分，并创建 Document 对象
    documents = []
    for idx, (title, text, start_pos, end_pos) in enumerate(semantic_chunks):
        # 将标题注入到每个子块中，提升 embedding 关联性
        injected_text = f"[{title}]\n\n{text}"
        
        # 使用 RecursiveSplitter 对注入标题后的文本进行切分
        sub_texts = splitter.split_text(injected_text)
        
        for sub_idx, sub_text in enumerate(sub_texts):
            doc = Document(
                page_content=sub_text,
                metadata={
                    "doc_id": "test",
                    "section_title": title,
                    "semantic_chunk_id": idx,  # 原始语义块ID
                    "sub_chunk_id": sub_idx,   # 二次切分ID
                    "start_index": start_pos,
                    "end_index": end_pos,
                    "original_length": len(text) # 原始语义块长度，可用于调试
                }
            )
            documents.append(doc)
    
    return documents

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
print("正在执行语义分块（改写后）...")
# 这个函数现在直接返回 Document 对象列表
documents = semantic_split_by_headers_with_spans(content, max_chunk_size=512, chunk_overlap=64)
print(f"混合分块完成，共生成 {len(documents)} 个文档块")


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