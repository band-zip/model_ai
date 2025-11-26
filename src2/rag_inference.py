from langchain_chroma import Chroma
from langchain_community.embeddings import ModelScopeEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from modelscope.hub.snapshot_download import snapshot_download
from pathlib import Path
import json, os, random, numpy as np, torch, sys, argparse, re, logging
from memory.qa_memory import SchoolQAMemory
from typing import Dict, Any, List
from langchain_core.runnables import RunnableParallel

parser = argparse.ArgumentParser(description='校园问答系统')
parser.add_argument('--root-dir', type=str, help='项目根目录路径')
parser.add_argument('--debug', action='store_true', help='启用调试模式')
args = parser.parse_args()
# 配置路径
if args.root_dir:
    project_root = Path(args.root_dir).resolve()
    
else:
    current_script_path = Path(__file__).resolve()
    project_root = current_script_path.parent.parent

sys.path.append(str(project_root))

base_dir = project_root
embeddings_cache = base_dir / "models" / "embeddings"
chroma_path = base_dir / "models" / "chroma_db"
output_path = base_dir / "outputs"
template_dir = base_dir / "configs" / "prompt_templates"

for dir_path in [embeddings_cache, chroma_path, output_path, template_dir]:
    dir_path.mkdir(parents=True, exist_ok=True)

# 初始化模板管理器
from configs.prompt_templates import PromptTemplateManager
template_manager = PromptTemplateManager(template_dir) # 模板管理

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 模型配置
chinese_model_id = "damo/nlp_gte_sentence-embedding_chinese-base"
model_save_path = embeddings_cache / "damo" / "nlp_gte_sentence-embedding_chinese-base"

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(42)  # 固定随机种子

# 常量定义
ALLOWED_FACT_KEYS = {'用户', '身份', '专业', '学院', '班级', '学号', '工号', '姓名', '年级'}

def extract_facts_with_llm(question: str, answer: str, conversation_history: str, llm_instance) -> List[str]:
    # 使用LLM从对话中提取用户事实（姓名、身份等）
    fact_extraction_prompt = f"""你是一个信息提取助手。请从以下对话中提取用户的个人信息。

    对话历史：
    {conversation_history}

    当前问题：{question}
    当前回答：{answer}

    请仔细分析对话，提取以下类型的用户信息（如果存在）：
    - 姓名：用户提到的自己的名字
    - 身份：用户是学生、教师还是管理员
    - 其他信息：学号、专业、学院、班级、年级等

    **重要规则：**
    1. 只提取用户**明确说明**的信息，不要猜测或推断
    2. 如果用户说"我叫XXX"，提取"姓名=XXX"
    3. 如果用户说"我是学生/教师/行政"，提取对应的身份（身份=学生/身份=教师/身份=行政）
    4. 如果信息不明确或不确定，不要提取
    5. 输出格式：每行一个事实，格式为"键=值"，例如：
    姓名=张三
    身份=学生

    如果没有可提取的信息，只输出"无"。
    **关键：只提取当前用户（对话发起者）声明的信息，忽略对其他人的描述**

    提取的事实："""

    try:
        response = llm_instance.invoke(fact_extraction_prompt)
        # 是否有 content 属性，如果有则取 content，如果没有则取 text 或者 result
        if hasattr(response, 'content'):
            text = response.content
        elif isinstance(response, dict):
            text = response.get("text") or response.get("result") or str(response)
        else:
            text = str(response)
        
        text = text.strip()
        
        # 解析提取的事实
        if text == "无" or not text:
            return []
        
        facts = []
        
        for line in text.split('\n'):
            line = line.strip()
            if not line:
                continue
            
            # 处理"键=值"格式
            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip()
                if key in ALLOWED_FACT_KEYS and value:
                    facts.append(f"{key}={value}")
        
        return facts
    except Exception as e:
        logger.warning(f"LLM事实提取失败: {e}")
        return []

def get_user_role(memory) -> str:
    """获取验证通过的用户角色，与验证逻辑保持一致"""
    facts_str = memory.get_facts_str().strip()
    if not facts_str:
        logger.debug("无用户事实，使用默认角色：student")
        return "student"
    
    facts_list = [line.strip() for line in facts_str.split('\n') if line.strip()]
    
    # 1. 优先检查明确的"身份"字段
    for fact in facts_list:
        if fact.startswith("身份=") or fact.startswith("身份:"):
            identity = fact.split("=", 1)[1].strip() if "=" in fact else fact.split(":", 1)[1].strip()
            
            IDENTITY_MAPPINGS = {
                # 管理员类
                "系统管理员": "system_admin",
                "超级管理员": "system_admin",
                "root": "system_admin",
                "管理员": "administrative",
                "行政": "administrative",
                "行政人员": "administrative",
                "管理人员": "administrative",
                "教务": "administrative",
                "后勤": "administrative",
                
                # 教师类
                "教师": "teacher",
                "老师": "teacher",
                "教授": "teacher",
                "讲师": "teacher",
                "导师": "teacher",
                
                # 学生类
                "学生": "student",
                "学员": "student",
                "同学": "student"
            }

            # 尝试精确匹配
            for raw_id, role in IDENTITY_MAPPINGS.items():
                if raw_id in identity:
                    logger.info(f"身份匹配: '{identity}' -> 角色 '{role}'")
                    return role
            
            # 模糊匹配：包含关键词
            if "管理" in identity and "系统管理" not in identity:
                logger.info(f"模糊匹配身份: '{identity}' -> 角色 'administrative'")
                return "administrative"
            elif "教师" in identity or "老师" in identity:
                logger.info(f"模糊匹配身份: '{identity}' -> 角色 'teacher'")
                return "teacher"
            elif "学生" in identity or "学员" in identity:
                logger.info(f"模糊匹配身份: '{identity}' -> 角色 'student'")
                return "student"
            
            logger.warning(f"未识别的身份: '{identity}'，使用默认角色 student")
    
    # 2. 检查"角色"字段作为备选
    for fact in facts_list:
        if fact.startswith("角色=") or fact.startswith("角色:"):
            role_val = fact.split("=", 1)[1].strip() if "=" in fact else fact.split(":", 1)[1].strip()
            if "教师" in role_val or "老师" in role_val:
                return "teacher"
            elif "行政" in role_val or "管理" in role_val:
                return "administrative"
    
    # 3. 检查历史消息中的明确声明
    history_str = str(memory.history.messages[-5:])  # 检查最近5条消息
    history_lower = history_str.lower()
    logger.debug(f"检查历史消息: {history_lower[:100]}...")
    
    if any(phrase in history_lower for phrase in ["我是教师", "我是老师", "身份是教师", "角色是教师"]):
        logger.info("从历史消息推断角色: teacher")
        return "teacher"
    elif any(phrase in history_lower for phrase in ["我是行政", "我是行政人员", "我是管理人员", "身份是行政"]):
        logger.info("从历史消息推断角色: administrative")
        return "administrative"
    elif "我是学生" in history_lower or "身份是学生" in history_lower:
        logger.info("从历史消息推断角色: student")
        return "student"
    
    # 4. 默认值
    logger.info("无明确身份标识，使用默认角色: student")
    return "student"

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
    collection_name="test_kb"
)

# 4. 初始化 LLM
llm = OllamaLLM(model="qwen2.5vl:7b", temperature=0)

# 专门用于存储用户事实
user_facts_vectorstore = Chroma(
    collection_name="user_facts",
    embedding_function=embedding,
    persist_directory=str(chroma_path)
)

# 专门用于存储对话历史片段
conversation_history_vectorstore = Chroma(
    collection_name="conversation_history",
    embedding_function=embedding,
    persist_directory=str(chroma_path)
)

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

        # 关键词判断文档类型
        if "流程" in title or "步骤" in title or "方法" in title or "如何" in content[:60]:
            doc_type = "[流程说明]"
        elif "须知" in title or "规定" in title or "条例" in title or "要求" in title or "严禁" in content[:60] or "禁止" in content[:60]:
            doc_type = "[管理规定]"
        elif "申请" in title or "表单" in title or "材料" in title:
            doc_type = "[申请材料]"
        else:
            doc_type = "[相关信息]"

        block = (
            f"[引用：doc_id={doc_id} span=[{start},{end}]]\n"
            f"{doc_type}\n"
            f"{content}"
        )
        formatted.append(block)
    return "\n\n".join(formatted)

def create_memory_augmented_rag_chain(memory: SchoolQAMemory, user_facts_db: Chroma, conv_history_db: Chroma):
    
    PROFILE_KEYS = {'身份', '角色'}  # 仅用于用户画像
    ALLOWED_PROFILES = ['教师', '学生', '行政']  # 有效的用户画像
    
    def retrieve_and_prepare_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
        question = inputs["question"]
        original_question = question
        memory_instance = inputs["memory_instance"] # 获取memory实例，里面有user_id
        user_profile = memory_instance.get_facts_str().strip() or "无已知用户信息"
        conversation_history = memory_instance.get_formatted_history(max_turns=3)

        # 1. 检索主知识库文档
        context_docs = vectorstore.similarity_search(question, k=5)

        # 2. 检索相关用户事实
        user_facts_docs = user_facts_db.similarity_search(question, k=3, filter={"user_id": memory_instance.user_id})
        user_facts_str = "\n".join([doc.page_content for doc in user_facts_docs])

        # 3. 检索相关对话历史片段
        conv_history_docs = conv_history_db.similarity_search(question, k=3, filter={"user_id": memory_instance.user_id})
        conv_history_str = "\n".join([doc.page_content for doc in conv_history_docs])
        
        # 如果当前问题很短或很模糊，可能误匹配到历史，需要过滤
        if conv_history_str:
            import re as re_module
            question_words = set(re_module.findall(r'\w+', question.lower()))
            history_words = set(re_module.findall(r'\w+', conv_history_str.lower()))
            # 计算问题与历史的词汇重叠度
            if len(question_words) > 0:
                overlap = len(question_words & history_words) / max(len(question_words), 1)
                if overlap < 0.3:  # 重叠度低于30%，可能不相关
                    conv_history_str = ""  # 过滤掉历史
                    logger.debug(f"过滤不相关的对话历史，问题与历史重叠度: {overlap:.2f}")

        # 4. 格式化主知识库文档
        formatted_context = format_docs(context_docs)

        # 5. 构建注入 Prompt 的用户信息字符串
        user_info_parts = []
        if user_facts_str:
            user_info_parts.append(f"[用户事实]\n{user_facts_str}")
        if conv_history_str:
            user_info_parts.append(f"[相关对话历史]\n{conv_history_str}")
        user_info_str = "\n\n".join(user_info_parts)

        # 6. 构建最终的 enriched_question
        enriched_question = question
        if user_info_str:
            enriched_question = f"{user_info_str}\n\n[当前问题]\n{question}\n\n**注意**：请只回答当前问题，不要延续对话历史中的其他话题。"

        # 7. 根据用户角色动态获取模板
        current_role = get_user_role(memory_instance)
        # template = template_manager.get_optimal_template(user_role=current_role)
        template = template_manager.get_template("gov_data_calc", user_role=current_role)
        
        return {
            "context": formatted_context,
            "question": enriched_question,
            "original_question": original_question,
            "memory_instance": memory_instance,
            "user_role": current_role,
            "template": template,
            "user_profile": user_profile,
            "conversation_history": conversation_history
        }

    # 调用 LLM，尝试解析 JSON 返回
    def call_llm_raw(inputs: Dict[str, Any]) -> Any:
        context = inputs["context"]
        enriched_question = inputs["question"]
        user_profile = inputs["user_profile"]
        conversation_history = inputs["conversation_history"]
        template = inputs["template"]
        
        # 动态创建prompt
        dynamic_prompt = ChatPromptTemplate.from_messages([
            ("system", template["system_prompt"]),
            ("human", template["user_template"]),
        ])
        
        # 构造 prompt 输入（相同 key 名称）
        prompt_value = dynamic_prompt.invoke({"context": context, "question": enriched_question, "user_profile":user_profile, "conversation_history":conversation_history})
        raw_output = llm.invoke(prompt_value)
        
        # 统一拿到字符串
        if hasattr(raw_output, 'content'):
            text = raw_output.content
        elif isinstance(raw_output, dict):
            # 某些 wrapper 返回 dict 包含 "text"/"result"
            text = raw_output.get("text") or raw_output.get("result") or str(raw_output)
        else:
            text = str(raw_output)
        
        text = text.strip()
        
        # 尝试解析 JSON
        try:
            parsed = json.loads(text)
            return parsed  # 返回 dict
        except Exception:
            # 尝试从文本中提取第一个 JSON 对象（宽容解析）
            m = re.search(r'(\{.*\})', text, flags=re.S)
            if m:
                try:
                    parsed = json.loads(m.group(1))
                    return parsed
                except Exception:
                    pass
        
        return text # 回退：返回原始字符串
    
    # 1. 检索并准备输入
    retrieval_and_prepare_step = RunnableLambda(retrieve_and_prepare_inputs)

    # 2. 并行执行：LLM 调用 (获取原始字符串) 和 传递原始信息
    llm_and_passthrough = RunnableParallel({
        "llm_raw_output": call_llm_raw, # 获取原始字符串输出
        "original_question": lambda x: x["original_question"],
        "memory_instance": lambda x: x["memory_instance"]
    })

    # 3. 更新记忆 (不再解析 JSON，直接处理原始字符串作为 answer)
    def update_memory_step(inputs: Dict[str, Any]) -> Dict[str, Any]:
        llm_out = inputs["llm_raw_output"]
        original_question = inputs["original_question"]
        memory_instance = inputs["memory_instance"]
        current_role = inputs.get("user_role", "student")

        result = {
            "id": "",
            "answer": "",
            "entities": [],
            "memory_write": {"facts": [], "ttl_rounds": 3},
        }

        # 如果 llm_out 是 dict按 schema 取值
        if isinstance(llm_out, dict):
            result["id"] = llm_out.get("id", "")
            result["answer"] = llm_out.get("answer", "") or ""
            result["entities"] = llm_out.get("entities", []) or []
            result["memory_write"] = llm_out.get("memory_write", {"facts": [], "ttl_rounds": 3}) or {"facts": [], "ttl_rounds": 3}
        else:
            # 回退：把原始文本作为 answer 并尝试从文本中提取简单 facts
            result["answer"] = str(llm_out)

            facts_match = re.search(r'记忆更新:\s*(.*)', result["answer"])
            if facts_match:
                facts_text = facts_match.group(1).strip()
                fact_pairs = [pair.strip() for pair in facts_text.split(',')]
                extracted_facts = []
                for pair in fact_pairs:
                    if '=' in pair:
                        key, value = pair.split('=', 1)
                        key = key.strip()
                        value = value.strip()
                        if key in ALLOWED_FACT_KEYS:
                            extracted_facts.append(f"{key}={value}")
                if extracted_facts:
                    result["memory_write"]["facts"] = extracted_facts

        # 继续原有写记忆/持久化逻辑
        memory_instance.add_human_message(original_question)
        memory_instance.add_ai_message(result["answer"])

        # 使用LLM提取事实
        conversation_history = memory_instance.get_chat_history_str()
        llm_extracted_facts = extract_facts_with_llm(
            original_question, 
            result["answer"], 
            conversation_history, 
            llm
        )

        # 合并LLM提取的事实和已有事实
        if llm_extracted_facts:
            existing_facts = result["memory_write"].get("facts", [])

            # 验证并过滤关键事实
            verified_facts = []
            for fact in existing_facts + llm_extracted_facts:
                if '=' in fact:
                    key = fact.split('=', 1)[0].strip()
                    # 检查是否是需要验证的关键字段(身份/角色)
                    if key in PROFILE_KEYS:  # PROFILE_KEYS = {'身份', '角色'}
                        if verify_critical_fact_change(fact, current_role, original_question):
                            verified_facts.append(fact)
                        else:
                            logger.info(f"过滤未验证的画像变更: {fact}")
                    else:
                        verified_facts.append(fact)
                else:
                    verified_facts.append(fact)

            # 去重合并（使用dict保持顺序）
            all_facts_dict = {}
            for fact in existing_facts + llm_extracted_facts:
                if '=' in fact:
                    key = fact.split('=', 1)[0].strip()
                    all_facts_dict[key] = fact  # 后面的覆盖前面的
            all_facts = list(all_facts_dict.values())
            result["memory_write"]["facts"] = all_facts
            logger.info(f"LLM提取的事实: {', '.join(llm_extracted_facts)}")

        conversation_summary = f"用户: {original_question}\n助手: {result['answer']}"
        conv_history_db.add_texts(
            texts=[conversation_summary],
            metadatas=[{"round": len(memory_instance.history.messages) // 2, "user_id": memory_instance.user_id}]
        )

        raw_facts = result["memory_write"].get("facts", [])
        ttl_rounds = result["memory_write"].get("ttl_rounds", 3)
        
        if raw_facts:
            normalized_facts = []
            for fact in raw_facts:
                fact = fact.strip()
                if not fact:
                    continue
                if ":" in fact and "=" not in fact:
                    parts = fact.split(":", 1)
                    key = parts[0].strip()
                    value = parts[1].strip()
                    fact = f"{key}={value}"
                if "=" in fact:
                    key = fact.split("=", 1)[0].strip()
                    
                    if key in ALLOWED_FACT_KEYS:
                        if key in PROFILE_KEYS:
                            # 再次验证关键字段
                            if verify_critical_fact_change(fact, current_role, original_question):
                                normalized_facts.append(fact)
                            else:
                                logger.warning(f"规范化阶段过滤画像变更: {fact}")
                        else:
                            normalized_facts.append(fact)

            if normalized_facts:
                standardized_facts = []
                for fact in normalized_facts:
                    if fact.startswith("身份="):
                        raw_identity = fact.split("=", 1)[1].strip()
                        
                        # 精确映射身份
                        if any(keyword in raw_identity for keyword in ["系统管理员", "超级管理员", "root"]):
                            standardized_identity = "系统管理员"
                        elif any(keyword in raw_identity for keyword in ["管理员", "行政", "教务", "后勤"]):
                            standardized_identity = "行政"
                        elif "教师" in raw_identity or "老师" in raw_identity:
                            standardized_identity = "教师"
                        elif "学生" in raw_identity:
                            standardized_identity = "学生"
                        else:
                            standardized_identity = raw_identity  # 保留原始值
                        
                        standardized_facts.append(f"身份={standardized_identity}")
                        logger.debug(f"标准化身份: '{raw_identity}' -> '{standardized_identity}'")
                    else:
                        standardized_facts.append(fact)

                # 1. 存储到向量库
                user_facts_db.add_texts(
                    texts=standardized_facts,
                    metadatas=[{"ttl_rounds": ttl_rounds, "added_at_round": len(memory_instance.history.messages) // 2, 
                                "user_id": memory_instance.user_id} for _ in standardized_facts]
                )
                logger.info(f"更新向量库记忆 (TTL={ttl_rounds}轮): {', '.join(standardized_facts)}")

                # 2. 同步到 SchoolQAMemory 对象
                # 对于稳定事实（姓名、身份等），使用更长的TTL
                stable_fact_ttl = 999  # 稳定事实永久保存
                memory_instance.update_facts(standardized_facts, ttl_rounds=stable_fact_ttl)
                logger.info(f"更新长期记忆: {', '.join(standardized_facts)}")

        return result
    
    def verify_critical_fact_change(fact: str, current_role: str, original_question: str) -> bool:
        """验证用户画像字段变更是否合理"""
        if '=' not in fact:
            return True
            
        key, value_str = fact.split('=', 1)
        key = key.strip()

        raw_value = value_str.strip()
        value_lower = raw_value.lower()

        if key not in PROFILE_KEYS:
            return True
        
        # 有效身份映射
        VALID_MAPPINGS = {
            '管理员': '行政',
            '管理人员': '行政',
            '教务': '行政',
            '老师': '教师',
            '教授': '教师',
            '讲师': '教师',
            '同学': '学生',
            '学员': '学生'
        }

        # 1. 先尝试映射
        normalized_value = raw_value  # 初始化为原始值
        for invalid, valid in VALID_MAPPINGS.items():
            if invalid.lower() in value_lower:  # 使用小写版本比较
                normalized_value = valid
                break
        
        # 2. 验证是否为有效画像
        VALID_PROFILES = ['教师', '学生', '行政']
        is_valid = normalized_value in VALID_PROFILES
    
        if not is_valid:
            logger.warning(f"拒绝无效的用户画像变更: '{raw_value}' -> 映射为 '{normalized_value}' (有效选项: {', '.join(VALID_PROFILES)})")
            return False
            
        # 3. 检查用户是否在问题中明确声明
        lower_question = original_question.lower()
        explicit_phrases = [
            "我是", "我是一名", "我的身份是", "我的角色是",
            "身份是", "角色是", "属于", "归属于"
        ]
        
        if not any(phrase in lower_question for phrase in explicit_phrases):
            logger.warning(f"拒绝未明确声明的用户画像变更: {fact}，问题: '{original_question[:30]}...'")
            return False
        
        logger.info(f"接受用户画像变更: '{raw_value}' -> 有效身份 '{normalized_value}'")
        return True
      

    # 4. 完整链
    full_chain = (
        retrieval_and_prepare_step # -> {"context": "...", "question": "...", "original_question": "...", "memory_instance": ..., "template": ...}
        | llm_and_passthrough # -> {"llm_raw_output": "...", "original_question": "...", "memory_instance": ...}
        | RunnableLambda(update_memory_step) # -> {"answer": "...", "memory_write": {...}}
    )

    return full_chain


if __name__ == "__main__":
    debug_mode = args.debug  # 使用全局 args
    
    user_id = "22"
    memory = SchoolQAMemory(user_id=user_id, max_messages=2)
    print("校园问答系统启动")

    rag_chain_with_memory = create_memory_augmented_rag_chain(memory, user_facts_vectorstore, conversation_history_vectorstore)

    question_id_counter = 1
    total_result = {}

    while True:
        user_input = input("\n学生/老师/行政人员(按 Enter 键退出): ").strip()
        if not user_input or user_input.lower() in ["quit", "exit"]:
            break

        # --- 调试输出（条件化） ---
        if debug_mode:
            current_facts_docs = user_facts_vectorstore.similarity_search(user_input, k=5, filter={"user_id": user_id})
            current_facts_str = "\n".join([doc.page_content for doc in current_facts_docs])
            print(f"[DEBUG] 检索到的相关用户事实:\n{current_facts_str or '无'}")

            current_conv_docs = conversation_history_vectorstore.similarity_search(user_input, k=5, filter={"user_id": user_id})
            current_conv_str = "\n".join([doc.page_content for doc in current_conv_docs])
            print(f"[DEBUG] 检索到的相关对话历史:\n{current_conv_str or '无'}")

        # 调用增强的 RAG 链
        try:
            inputs = {"question": user_input, "memory_instance": memory}
            result = rag_chain_with_memory.invoke(inputs)
            # 为每个问题生成一个 ID
            result["id"] = f"q{question_id_counter:03d}"
        except Exception as e:
            logger.error(f"链执行失败: {e}", exc_info=True)
            result = {
                "id": f"q{question_id_counter:03d}",
                "answer": "抱歉，我暂时无法回答这个问题。",
                "entities":[{"text":"","type":"FIELD"}],
                "memory_write": {"facts": [], "ttl_rounds": 1}
            }

        # 处理 citations
        retrieved_docs_for_citation = vectorstore.similarity_search(user_input, k=3)
        result["citations"] = []
        for doc in retrieved_docs_for_citation:
            start = doc.metadata.get("start_index", 0)
            end = doc.metadata.get("end_index", start + len(doc.page_content))
            doc_id = doc.metadata.get("doc_id", "unknown")
            citation_entry = {
                "doc_id": doc_id, 
                "span": [start, end],
                "chunk_index": doc.metadata.get("chunk_index", None)
            }
            result["citations"].append(citation_entry)

            logger.info(f"[CITATION] doc_id={doc_id}, span=[{start}, {end}], chunk_index={doc.metadata.get('chunk_index', 'N/A')}")

        print(f"\n回答: {result['answer']}")
        if result.get("memory_write", {}).get("facts"):
            raw_facts = result["memory_write"]["facts"]
            print(f"推理状态: {', '.join(raw_facts)}")

        total_result[result["id"]] = result
        question_id_counter += 1

    output_path.mkdir(parents=True, exist_ok=True)
    output_file = output_path / "submission_task1.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(total_result, f, ensure_ascii=False, indent=2)
    logger.info(f"结果已保存到: {output_file}")
    print(f"\n共处理 {len(total_result)} 个问题，结果已保存")


   