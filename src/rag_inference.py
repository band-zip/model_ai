from langchain_chroma import Chroma
from langchain_community.embeddings import ModelScopeEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from typing import List
from modelscope.hub.snapshot_download import snapshot_download
from pathlib import Path
import json, os, random, numpy as np, torch

from memory.qa_memory import SchoolQAMemory
from configs.prompt_templates import PromptTemplateManager

# === 配置路径 ===
base_dir = Path(__file__).resolve().parent.parent
embeddings_cache = base_dir / "models/embeddings"
chroma_path = base_dir / "models/chroma_db"
output_path = base_dir / "outputs"
chinese_model_id = "damo/nlp_gte_sentence-embedding_chinese-base"
model_save_path = embeddings_cache / "damo" / "nlp_gte_sentence-embedding_chinese-base"
template_dir = base_dir / "configs" / "prompt_templates"
template_manager = PromptTemplateManager(template_dir)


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

def get_user_role(memory) -> str:
    # 从记忆中获取用户角色，没有则 anonymous
    facts = memory.get_facts_str().split('\n')
    for fact in facts:
        if fact.startswith("用户="):
            role = fact.split("=", 1)[1].strip()
            if role in {"学生", "教师", "行政"}:
                return role
    return "anonymous"

# 1. 确保 embedding 模型已下载
if not model_save_path.exists():
    print("正在下载中文 embedding 模型...")
    snapshot_download(
        chinese_model_id,
        revision="v1.0.0",
        cache_dir=str(embeddings_cache)
    )

embedding = ModelScopeEmbeddings(model_id=str(model_save_path))


# 3. 加载已存在的向量库
print("正在加载向量库...")
if not (chroma_path / "chroma.sqlite3").exists():
    raise FileNotFoundError(f"向量库不存在！请先运行: python src/build_vectorstore.py")

vectorstore = Chroma(
    persist_directory=str(chroma_path),
    embedding_function=embedding,
    collection_name="kb_guide"
)
retriever = vectorstore.as_retriever()

# 4. 初始化 LLM
llm = OllamaLLM(model="qwen2.5vl:7b", temperature=0)

# 5. 定义输出解析器和提示模板
parser = JsonOutputParser(pydantic_object=RAGResponse)
format_instructions = parser.get_format_instructions()

system_prompt = """你是一个教务处智能助理，请严格按以下规则回答：

1.  **只要上下文包含与问题相关的流程、步骤、规定或指引，就应整合信息并回答**；
   仅当完全无关或内容为空时，才回答：“抱歉，该问题不在我的知识范围内，请咨询相关部门。”
2. **推理用户身份时，必须选择最可能的单一身份**（学生 / 教师 / 行政），禁止列出多个。例如：
   - 提问“如何申请食堂活动”“怎么选修课” → 默认为“学生”；
   - 提问“如何审批学生活动” → 可能为“行政”；
   - 无法确定用户身份时，要引导用户输入身份。
3. **回答必须结构清晰**：
   - 流程类问题用“### 一、申请流程” + 分步骤；
   - 规定类内容用“### 二、使用须知” + 分条目；
   - 明确区分条件分支（如“若涉及校外人员...”）。
4. **memory_write.facts 只能包含可持久化的用户状态**，例如：
   - "用户=学生"
   - "专业=计算机科学"
   - "学院=信息工程学院"
   - 不得包含规则、流程、条款或临时信息！
5. 不要在 answer 中重复 facts 内容。
"""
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
    seen_doc_ids = set()
    unique_docs = []
    for doc in docs:
        doc_id = doc.metadata.get("doc_id", "unknown")
        if doc_id not in seen_doc_ids:
            seen_doc_ids.add(doc_id)
            unique_docs.append(doc)
    
    formatted = []
    for doc in unique_docs:
        content = doc.page_content.strip()
        title = doc.metadata.get("title", "")
        doc_id = doc.metadata.get("doc_id", "unknown")
        start = doc.metadata.get("start_index", 0)
        end = start + len(content)

        if "流程" in title or "步骤" in content[:60]:
            doc_type = "[流程说明]"
        elif "须知" in title or "规定" in title or "要点" in content[:60] or "严禁" in content[:60]:
            doc_type = "[管理规定]"
        else:
            doc_type = "[相关信息]"

        block = (
            f"[引用：doc_id={doc_id} span=[{start},{end}]]\n"
            f"{doc_type}\n"
            f"{content}"
        )
        formatted.append(block)
    return "\n\n".join(formatted)


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | parser
)

def rewrite_query(llm, chat_history: str, current_question: str, max_retries=2) -> str:
    if not chat_history.strip():
        return current_question

    prompt = f"""你是一个智能问答助手，请将用户的当前问题改写成一个**独立、完整、无指代**的问题。
        要求：
        - 必须保留原意；
        - 替换掉“它”、“那个”、“刚才”、“上面说的”等模糊指代；
        - 不要添加新信息；
        - 只输出改写后的问题，不要任何解释、前缀或标点结尾。

        对话历史：
        {chat_history}

        当前问题：
        {current_question}

        改写后的问题："""

    for _ in range(max_retries):
        try:
            response = llm.invoke(prompt)
            rewritten = response.strip() # 字符串
            if rewritten and rewritten != current_question and len(rewritten) <= 200:
                return rewritten
        except Exception as e:
            continue  # 重试或最终回退
    return current_question

def get_recent_chat_history(memory, max_rounds=1):
    messages = memory.history.messages
    recent_msgs = messages[-(max_rounds * 2):] if messages else []
    history_lines = []
    for msg in recent_msgs:
        role = "User" if msg.type == "human" else "AI"
        history_lines.append(f"{role}: {msg.content}")
    return "\n".join(history_lines)


if __name__ == "__main__":
    user_id = "230200401"
    memory = SchoolQAMemory(user_id=user_id)
    print("校园问答系统启动（记忆最近3轮）")
    
    # 定义合法记忆字段
    ALLOWED_FACT_KEYS = {'用户', '身份', '专业', '学院', '班级', '学号', '工号', '姓名', '年级'}

    question_id_counter = 1
    total_result = {}

    while True:
        user_input = input("\n学生/老师/行政人员: ").strip()
        if not user_input or user_input.lower() in ["quit", "exit"]:
            break

        # === 1. 获取当前有效的用户事实（不再仅限"user="）===
        facts_str = memory.get_facts_str().strip()
        print(f"[DEBUG] 当前有效记忆:\n{facts_str or '无'}")

        # === 2. 获取最近1轮对话用于重写问题 ===
        chat_history_for_rewrite = get_recent_chat_history(memory, max_rounds=1)

        # === 3. 重写当前问题（解决指代）===
        rewritten_query = rewrite_query(llm, chat_history_for_rewrite, user_input)
        print(f"[DEBUG] 重写后的问题: '{rewritten_query}'")

        # === 4. 用重写后的问题进行检索 ===
        retrieved_docs = retriever.invoke(rewritten_query)
        # 去重
        seen_doc_ids = set()
        unique_retrieved_docs = []
        for doc in retrieved_docs:
            doc_id = doc.metadata.get("doc_id", "unknown")
            if doc_id not in seen_doc_ids:
                seen_doc_ids.add(doc_id)
                unique_retrieved_docs.append(doc)
        context_str = format_docs(unique_retrieved_docs)

        # === 5. 构建给 LLM 的完整输入（含用户信息）===
        enriched_question = rewritten_query
        if facts_str:
            enriched_question = f"[用户信息]\n{facts_str}\n\n[问题]\n{rewritten_query}"

        # === 6. 调用 LLM 生成回答 ===
        try:
            chain_without_retriever = prompt | llm | parser
            result = chain_without_retriever.invoke({
                "context": context_str,
                "question": enriched_question
            })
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

        # === 7. 处理 citations（用于 output.json）===
        result["citations"] = []
        for doc in unique_retrieved_docs:
            start = doc.metadata.get("start_index", 0)
            end = start + len(doc.page_content)
            doc_id = doc.metadata.get("doc_id", "unknown")
            result["citations"].append({"doc id": doc_id, "span": [start, end]})

        # 调试输出
        print(f"\n🔍【DEBUG】检索结果详情 (query: '{rewritten_query}')")
        for i, doc in enumerate(unique_retrieved_docs, 1):
            doc_id = doc.metadata.get("doc_id", "unknown")
            title = doc.metadata.get("title", "N/A")
            # 由于Chroma不直接返回分数，我们省略相似度显示
            preview = doc.page_content[:80].replace('\n', ' ')
            print(f"  [{i}] 文档ID: {doc_id} | 标题: {title}")
            print(f"       预览: {preview}...")
        print(f"✅ 最终使用 {len(unique_retrieved_docs)} 个文档生成回答")

        # === 8. 更新记忆（单一、智能更新点）===
        # 先添加对话历史
        memory.add_human_message(user_input)
        memory.add_ai_message(result["answer"])
        
        # 智能更新事实 - 核心优化点
        if isinstance(result.get("memory_write"), dict):
            raw_facts = result["memory_write"].get("facts", [])
            ttl_rounds = result["memory_write"].get("ttl_rounds", 3)  # 获取TTL值
            
            if raw_facts:
                # 规范化事实并应用白名单
                normalized_facts = []
                for fact in raw_facts:
                    fact = fact.strip()
                    if not fact:
                        continue
                    
                    # 统一格式为 key=value
                    if ":" in fact and "=" not in fact:
                        parts = fact.split(":", 1)
                        key = parts[0].strip()
                        value = parts[1].strip()
                        fact = f"{key}={value}"
                    
                    if "=" in fact:
                        key = fact.split("=", 1)[0].strip()
                        if key in ALLOWED_FACT_KEYS:
                            normalized_facts.append(fact)
                
                # 调用update_facts并传递TTL
                if normalized_facts:
                    memory.update_facts(normalized_facts, ttl_rounds)
                    print(f"🧠 更新记忆 (TTL={ttl_rounds}轮): {', '.join(normalized_facts)}")
                    print(f"💾 当前完整记忆状态:\n{memory.get_facts_str() or '无'}")
        else:
            # 兼容旧格式
            raw_facts = result.get("memory_write", {}).get("facts", [])
            if raw_facts:
                memory.update_facts(raw_facts)

        # === 9. 输出结果 ===
        print(f"\n回答: {result['answer']}")
        if result.get("memory_write", {}).get("facts"):
            raw_facts = result["memory_write"]["facts"]
            print(f"推理状态: {', '.join(raw_facts)}")

        total_result[result["id"]] = result
        question_id_counter += 1

    # === 10. 保存最终结果 ===
    output_path.mkdir(parents=True, exist_ok=True)
    output_file = output_path / "submission_task1.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(total_result, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 问答结束，结果已保存至: {output_file}")
    print(f"📊 共处理 {question_id_counter-1} 个问题")