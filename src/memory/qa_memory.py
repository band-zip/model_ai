import json
from typing import List, Dict, Any
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import messages_to_dict, messages_from_dict
from pathlib import Path

class SchoolQAMemory:
    def __init__(self, user_id = "default", max_messages = 3, long_term_dir = None):
        self.user_id = user_id
        self.history = ChatMessageHistory()
        self.max_messages = 6  # 3轮 × 2条
        self.user_facts: List[str] = []  # 存储 memory_write.facts

        # 长期记忆
        if long_term_dir is None:
            current_file = Path(__file__).resolve()
            project_root = current_file.parent.parent.parent
            long_term_dir = project_root / "models" / "long_term_memory"

        self.long_term_dir = Path(long_term_dir)
        self.long_term_dir.mkdir(parents=True, exist_ok=True)
        self.long_term_file = self.long_term_dir / f"{user_id}.json"

        self.load_long_term_memory()

    def load_long_term_memory(self):
        if self.long_term_file.exists():
            with open(self.long_term_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                loaded_facts = data.get("facts", [])
                if isinstance(loaded_facts, list):
                    self.user_facts = loaded_facts # 覆盖
                self.current_facts.update(data.get("facts", []))
                print("加载长期记忆:", self.current_facts)

    def save_long_term_memory(self):
        stable_facts = []
        for fact in self.user_facts:
            if "=" in fact:
                key = fact.split("=", 1)[0].strip()
                if key in {"用户", "学号", "姓名", "专业", "年级", "学院"}:
                    stable_facts.append(fact)
        if stable_facts:
            with open(self.long_term_file, 'w', encoding='utf-8') as f:
                json.dump({"facts": stable_facts}, f, ensure_ascii=False, indent=2)
            print("保存长期记忆:", stable_facts)
        

    def add_human_message(self, content: str):
        self.history.add_user_message(content)
        self._trim_history()

    def add_ai_message(self, content: str):
        self.history.add_ai_message(content)
        self._trim_history()

    def update_facts(self, new_facts: List[str]):
        """更新用户事实（覆盖或追加，这里简单追加去重）"""
        existing_set = set(self.user_facts)
        for fact in new_facts:
            if fact and fact not in existing_set:
                self.user_facts.append(fact)
                existing_set.add(fact)
        self.save_long_term_memory

    def get_facts_str(self) -> str:
        """返回格式化的用户事实字符串"""
        if not self.user_facts:
            return ""
        return "[用户状态]\n" + "\n".join(f"- {fact}" for fact in self.user_facts)

    def get_chat_history_str(self) -> str:
        lines = []
        for msg in self.history.messages:
            role = "Human" if msg.type == "human" else "AI"
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)

    def _trim_history(self): # 滑动窗口
        while len(self.history.messages) > self.max_messages:
            self.history.messages.pop(0)

    def save_to_file(self, filepath: str):
        data = {
            "messages": messages_to_dict(self.history.messages),
            "facts": self.user_facts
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
        self.user_facts = data.get("facts", [])
        self._trim_history()