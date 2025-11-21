from langchain_chroma import Chroma
# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.embeddings import ModelScopeEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from typing import List
from modelscope.hub.snapshot_download import snapshot_download
from pathlib import Path
from memory.qa_memory import SchoolQAMemory
import json

import os
import random
import numpy as np
import torch
base_dir = Path(__file__).resolve().parent.parent
embeddings_cache = base_dir / "models/embeddings"
class Entity(BaseModel):
    text: str = Field(description="提取的关键字段，如'身份证'、'学号'")
    type: str = Field(default="FIELD", description="实体类型")

class MemoryWrite(BaseModel):
    facts: List[str] = Field(description="推理出的用户状态或事实")
    ttl_rounds: int = Field(default=3, description="记忆保留轮数")

class RAGResponse(BaseModel):
    id: str = Field(description="问题唯一标识，如 q001")
    answer: str = Field(description="对问题的自然语言回答")
    entities: List[Entity] = Field(default_factory=list)
    memory_write: MemoryWrite


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(42)  # 固定随机种子


# === 配置路径 ===
base_dir = Path(__file__).resolve().parent.parent
embeddings_cache = base_dir / "models/embeddings"
chroma_path = base_dir / "models/chroma_db"
output_path = base_dir / "outputs"
chinese_model_id = "damo/nlp_gte_sentence-embedding_chinese-base"
model_save_path = embeddings_cache / "damo" / "nlp_gte_sentence-embedding_chinese-base"

# 1. 确保 embedding 模型已下载
if not model_save_path.exists():
    print("正在下载中文 embedding 模型...")
    snapshot_download(
        chinese_model_id,
        revision="v1.0.0",
        cache_dir=str(embeddings_cache)
    )

# if not (embeddings_cache / "damo/nlp_corom_sentence-embedding_english-base").exists():
#     print("首次运行，正在下载 embedding 模型...")
#     snapshot_download(
#         'nlp_gte_sentence-embedding_chinese-base',
#         revision='v1.0.0',
#         cache_dir=str(embeddings_cache)
#     )

# 2. 加载 embedding


embedding = ModelScopeEmbeddings(model_id=str(model_save_path))


# 3. 加载已存在的向量库
print("正在加载向量库...")
if not (chroma_path / "chroma.sqlite3").exists():
    raise FileNotFoundError(f"向量库不存在！请先运行: python src/build_vectorstore.py")

vectorstore = Chroma(
    persist_directory=str(chroma_path),
    embedding_function=embedding
)
retriever = vectorstore.as_retriever()

# 4. 初始化 LLM
llm = OllamaLLM(model="qwen2.5vl:7b", temperature=0)

# 5. 定义输出解析器和提示模板
parser = JsonOutputParser(pydantic_object=RAGResponse)
format_instructions = parser.get_format_instructions()

system_prompt = """你是一个教务处智能助理，具备以下能力 ：
1. **仅当上下文包含明确相关信息时才回答**；否则必须回答：“抱歉，该问题不在我的知识范围内，请咨询相关部门。”
2. **主动推理用户身份和状态**，例如：是否为学生(教师/学生/行政)、年级、专业、当前需求等。
3. 将推理结果写入 memory_write.facts，格式如："用户=学生"、"用户年级=大二"。（用户身份请推理出来，而其他信息不知道则不写）
4. 即使问题简单，也要尝试推断隐含身份信息。

注意：不要在 answer 中重复 facts 内容，只在 memory_write 中记录。"""

# 5. 定义提示模板
prompt_template = """
上下文:
{context}

问题: {question}

{format_instructions}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", prompt_template),
])
prompt = prompt.partial(format_instructions=format_instructions)

# 6. 构建 RAG 链
def format_docs(docs):
    formatted = []
    for doc in docs:
        doc_id = doc.metadata.get("doc_id", "unknown")
        start = doc.metadata.get("start_index", 0)
        end = start + len(doc.page_content)

        block = f"[引用：doc_id={doc_id} span=[{start},{end}]]\n{doc.page_content}\n"
        formatted.append(block)
    return "\n\n".join(formatted)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | parser
)


if __name__ == "__main__":
    user_id = "230200401"
    memory = SchoolQAMemory(user_id=user_id)  # 创建记忆对象
    print("校园问答系统启动（记忆最近3轮）")
    
    question_id_counter = 1
    total_result = {}

    while True:
        user_input = input("\n学生/老师/行政人员: ").strip()
        if not user_input or user_input.lower() in ["quit", "exit"]:
            break

        # === 1. 构建带记忆的问题 ===
        facts_str = memory.get_facts_str()
        chat_history_str = memory.get_chat_history_str()
        
        # 将记忆信息拼接到问题前面
        enriched_question = user_input
        if facts_str or chat_history_str:
            context_prefix = "\n".join(filter(None, [facts_str, chat_history_str]))
            enriched_question = f"[上下文]\n{context_prefix}\n\n[当前问题]\n{user_input}"

        # === 2. 调用 RAG 链 ===
        try:
            result = rag_chain.invoke(enriched_question)
            if not result.get("id"):
                result["id"] = f"q{question_id_counter:03d}"
        except Exception as e:
            print(f"模型解析失败: {e}")
            result = {
                "id": f"q{question_id_counter:03d}",
                "answer": "抱歉，我暂时无法回答这个问题。",
                "entities": [],
                "memory_write": {"facts": [], "ttl_rounds": 3}
            }

        # === 3. 处理 citations ===
        retrieved_docs = retriever.invoke(user_input)
        citations = []
        for doc in retrieved_docs:
            start = doc.metadata.get("start_index", 0)
            end = start + len(doc.page_content)
            doc_id = doc.metadata.get("doc_id", "unknown")
            citations.append({"doc id": doc_id, "span": [start, end]})
        result["citations"] = citations

        # === 4. 更新记忆 ===
        memory.add_human_message(user_input)
        memory.add_ai_message(result["answer"])
        
        # 更新用户事实
        facts = result.get("memory_write", {}).get("facts", [])
        if facts:
            memory.update_facts(facts)

        # === 5. 输出结果 ===
        print(f"\n回答: {result['answer']}")
        if facts:
            print(f"推理状态: {', '.join(facts)}")

        if retrieved_docs:
            print("引用文档:")
            for i, doc in enumerate(retrieved_docs, 1):
                doc_id = doc.metadata.get("doc_id", "unknown")
                content_preview = doc.page_content[:100].replace('\n', ' ')  # 截断预览
                print(f"[{i}] (doc_id={doc_id})\n   “{content_preview}...”")
        else:
            print("未检索到相关文档。")

        total_result[result["id"]] = result
        
        question_id_counter += 1

    # 8. 最终保存所有问答结果
    output_file = output_path / "submission_task1.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(total_result, f, ensure_ascii=False, indent=2)

