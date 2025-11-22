import json
from pathlib import Path

class PromptTemplateManager:
    """提示模板管理器，支持多模板、权限控制和版本管理"""
    def __init__(self, templates_dir: Path):
        self.templates_dir = templates_dir
        self.templates = {}
        self.load_templates()
    
    def load_templates(self):
        """从配置文件加载模板"""
        if not self.templates_dir.exists():
            self.templates_dir.mkdir(parents=True, exist_ok=True)
            self._create_default_templates()
        
        for template_file in self.templates_dir.glob("*.json"):
            with open(template_file, 'r', encoding='utf-8') as f:
                template_data = json.load(f)
                template_name = template_file.stem
                self.templates[template_name] = template_data
    
    def _create_default_templates(self):
        """创建默认模板（示例：校园问答模板）"""
        school_qa_template = {
            "system_prompt": """你是一个教务处智能助理，请严格按以下规则回答：
1. **回答原则**：只要上下文包含相关信息就应整合回答；仅当完全无关时才说"不在知识范围内"
2. **身份推理**：必须选择最可能的单一身份（学生/教师/行政）
3. **回答结构**：
   - 流程类：用"### 一、申请流程" + 分步骤
   - 规定类：用"### 二、使用须知" + 分条目
4. **记忆写入**：只包含可持久化状态，格式为"字段=值"，如"用户=学生"、"专业=大数据技术，其中，用户的身份有三种：教师/学生/行政"
5. **禁止行为**：不在answer中重复facts内容；不添加未在上下文中提及的信息""",
            "user_template": "上下文:\n{context}\n\n问题: {question}\n\n{format_instructions}",
            "required_fields": ["context", "question"],
            "permissions": ["student", "teacher", "admin", "anonymous"],
            "version": "1.2",
            "created_by": "system",
            "description": "校园教务问答专用模板"
        }
        
        with open(self.templates_dir / "school_qa.json", 'w', encoding='utf-8') as f:
            json.dump(school_qa_template, f, ensure_ascii=False, indent=2)
    
    def get_template(self, template_name: str, user_role: str = "anonymous") -> dict:
        """根据权限获取模板"""
        if template_name not in self.templates:
            raise ValueError(f"模板 '{template_name}' 不存在")
        
        template = self.templates[template_name]
        allowed_roles = template.get("permissions", ["anonymous"])
        
        # 权限验证：支持显式角色或"all"通配符
        if user_role not in allowed_roles and "all" not in allowed_roles:
            raise PermissionError(f"角色 '{user_role}' 无权使用模板 '{template_name}'")
        
        return template