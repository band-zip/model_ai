import json
from typing import List, Dict, Any
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import messages_to_dict, messages_from_dict

class SchoolQAMemory:
    def __init__(self):
        self.history = ChatMessageHistory()
        self.max_messages = 6  # 3轮 × 2条
        self.user_facts: List[str] = []  # 新增：存储 memory_write.facts

    def add_human_message(self, content: str):
        self.history.add_user_message(content)
        self._trim_history()

    def add_ai_message(self, content: str):
        self.history.add_ai_message(content)
        self._trim_history()

    def update_facts(self, new_facts: List[str]):
        """更新用户事实（覆盖或追加，这里简单追加去重）"""
        existing = set(self.user_facts)
        for fact in new_facts:
            if fact not in existing:
                self.user_facts.append(fact)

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
        self.history.messages = messages_from_dict(data["messages"])
        self.user_facts = data.get("facts", [])
        self._trim_history()