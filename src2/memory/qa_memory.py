from typing import List, Dict, Any, Optional
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import messages_to_dict
from pathlib import Path
import threading
import json
from datetime import datetime

# 文件锁
_FILE_LOCKS = {}
def get_file_lock(user_id: str):
    if user_id not in _FILE_LOCKS:
        _FILE_LOCKS[user_id] = threading.Lock()
    return _FILE_LOCKS[user_id]

class SchoolQAMemory:
    STABLE_FACT_KEYS = {"用户", "学号", "姓名", "专业", "年级", "学院", "班级", "联系电话", "身份", "工号"}
    TEMPORARY_FACT_KEYS = {"当前咨询", "最近问题", "关注点"}

    def __init__(self, user_id="default", max_messages=6, long_term_dir=None):
        self.user_id = user_id
        self.history = ChatMessageHistory()
        self.max_messages = max_messages  # 3轮 × 2条
        self.facts: List[str] = []  # 存储所有事实
        self.fact_metadata: Dict[str, Dict] = {}  # 每个事实的元数据

        # 长期记忆
        if long_term_dir is None:
            current_file = Path(__file__).resolve()
            project_root = current_file.parent.parent.parent
            long_term_dir = project_root / "models" / "long_term_memory"

        self.long_term_dir = Path(long_term_dir)
        self.long_term_dir.mkdir(parents=True, exist_ok=True)
        self.long_term_file = self.long_term_dir / f"{user_id}.json"

        self.load_long_term_memory()

    def _normalize_fact(self, fact: str) -> str:
        fact = fact.strip()
        if not fact:
            return ""
        
        # 处理 "key: value" 格式
        if ":" in fact and "=" not in fact:
            parts = fact.split(":", 1)
            key = parts[0].strip()
            value = parts[1].strip()
            return f"{key}={value}"
        
        # 处理 "key=value" 格式
        if "=" in fact:
            parts = fact.split("=", 1)
            key = parts[0].strip()
            value = parts[1].strip()
            return f"{key}={value}"
        
        return fact  # 无法格式化，则原样返回

    def _is_valid_fact(self, fact: str) -> bool:
        fact = self._normalize_fact(fact)
        if not fact:
            return False
        if "=" not in fact:
            return False
        key = fact.split("=", 1)[0].strip()
        return key in self.STABLE_FACT_KEYS or key in self.TEMPORARY_FACT_KEYS

    def load_long_term_memory(self):
        lock = get_file_lock(self.user_id)
        with lock:
            if not self.long_term_file.exists():
                return
            try: 
                with open(self.long_term_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    stable_facts = data.get("stable_facts", [])
                    
                    # 保留当前临时事实，只更新稳定事实
                    current_temp_facts = [
                        f for f in self.facts
                        if f.split("=", 1)[0].strip() not in self.STABLE_FACT_KEYS
                    ]
                    
                    # 合并临时事实和稳定事实
                    self.facts = current_temp_facts + stable_facts
                    self.facts = list(dict.fromkeys(self.facts))  # 去重，保持顺序

                    self.fact_metadata = data.get("metadata", {}) 
                    print(f"加载长期记忆: '{self.user_id}' 长期记忆 {len(stable_facts)} 个稳定事实")

            except Exception as e:
                print(f"加载长期记忆失败: {e}")

    def save_long_term_memory(self):
        lock = get_file_lock(self.user_id)
        with lock:
            try:
                stable_facts = []
                temp_facts = []

                for fact in self.facts:
                    if "=" in fact:
                        key = fact.split("=", 1)[0].strip()
                        if key in self.STABLE_FACT_KEYS:
                            stable_facts.append(fact)
                        else:
                            temp_facts.append(fact)
                
                with open(self.long_term_file, 'w', encoding='utf-8') as f:
                    json.dump({
                        "stable_facts": stable_facts,
                        "temporary_facts": temp_facts[:5],
                        "metadata": self.fact_metadata,
                        "last_updated": str(datetime.now())
                    }, f, ensure_ascii=False, indent=2)
                
                print(f"💾 保存用户: '{self.user_id}' 长期记忆 {len(stable_facts)} 个稳定事实 + {len(temp_facts)} 个临时事实")
            except Exception as e:
                print(f"⚠️ 保存长期记忆失败: {e}")

    def update_facts(self, new_facts: List[str], ttl_rounds: int = 3):
        """更新用户事实，支持TTL机制"""
        current_round = len(self.history.messages) // 2

        # 规范化新事实
        normalized_new = {}
        for new_fact in new_facts:
            fact = self._normalize_fact(new_fact)
            if not self._is_valid_fact(fact) or "=" not in fact:
                continue
            key, value = fact.split("=", 1)
            key = key.strip()
            normalized_new[key] = value.strip()

        # 更新现有事实（覆盖相同键）
        updated_facts = []
        for fact in self.facts:
            if "=" in fact:
                key, value = fact.split("=", 1)
                key = key.strip()

                # 检查是否要更新
                if key in normalized_new:
                    new_value = normalized_new.pop(key)
                    new_fact = f"{key}={new_value}"
                    updated_facts.append(new_fact)

                    self.fact_metadata[new_fact] = {
                        "added_at_round": current_round,
                        "ttl_rounds": ttl_rounds,
                        "type": "stable" if key in self.STABLE_FACT_KEYS else "temporary"
                    }
                else:
                    if not self._is_fact_expired(fact, current_round):
                        updated_facts.append(fact)
        
        # 添加剩余的新事实
        for key, value in normalized_new.items():
            new_fact = f"{key}={value}"
            updated_facts.append(new_fact)
            self.fact_metadata[new_fact] = {
                "added_at_round": current_round,
                "ttl_rounds": ttl_rounds,
                "type": "stable" if key in self.STABLE_FACT_KEYS else "temporary"
            }
        
        # 更新状态
        self.facts = list(dict.fromkeys(updated_facts))  # 去重，保持顺序
        self.save_long_term_memory()

    def _is_fact_expired(self, fact: str, current_round: int) -> bool:
        """检查事实是否过期"""
        meta = self.fact_metadata.get(fact, {})
        added_round = meta.get("added_at_round", 0)
        ttl = meta.get("ttl_rounds", 3)
        return (current_round - added_round) >= ttl

    def get_facts_str(self) -> str:
        """返回格式化的用户事实字符串"""
        current_round = len(self.history.messages) // 2
        
        # 只返回未过期的事实
        valid_facts = [
            fact for fact in self.facts 
            if not self._is_fact_expired(fact, current_round)
        ]
        
        if not valid_facts:
            return ""
        return "\n".join(valid_facts)

    def add_human_message(self, content: str):
        self.history.add_user_message(content)
        self._trim_history()

    def add_ai_message(self, content: str):
        self.history.add_ai_message(content)
        self._trim_history()
        self.save_long_term_memory()  # 自动保存长期记忆

    def get_chat_history_str(self) -> str:
        lines = []
        for msg in self.history.messages:
            role = "Human" if msg.type == "human" else "AI"
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)

    def _trim_history(self):  # 滑动窗口
        while len(self.history.messages) > self.max_messages:
            self.history.messages.pop(0)

    def save_to_file(self, filepath: str):
        data = {
            "messages": messages_to_dict(self.history.messages),
            "facts": self.facts,
            "metadata": self.fact_metadata
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_from_file(self, filepath: str):
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.history.messages = []
        for msg in data.get("messages", []):
            if msg["type"] == "human":
                self.history.add_user_message(msg["content"])
            else:
                self.history.add_ai_message(msg["content"])
        self.facts = data.get("facts", [])
        self.fact_metadata = data.get("metadata", {})  #加载时也加载元数据
        self._trim_history()

    def get_formatted_history(self, max_turns: int = 3) -> str:
        """获取格式化的对话历史，适合用于提示模板"""
        messages = self.history.messages[-(max_turns*2):]  # 获取最近的对话轮次
        formatted = []
        for i in range(0, len(messages), 2):
            if i+1 < len(messages):
                human_msg = messages[i].content.strip()
                ai_msg = messages[i+1].content.strip()
                formatted.append(f"用户: {human_msg}\n助手: {ai_msg}")
        
        return "\n\n".join(formatted) if formatted else "无历史对话"