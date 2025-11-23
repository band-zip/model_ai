import json, logging
from pathlib import Path
from datetime import datetime
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class PromptTemplateManager:
    """提示模板管理器，支持多模板、权限控制和版本管理"""
    
    def __init__(self, templates_dir: Path):
        self.templates_dir = templates_dir
        self.templates = {}
        logging.info(f"初始化模板管理器，模板目录: {self.templates_dir.absolute()}")
        self.load_templates()
    
    def load_templates(self):
        """从配置文件加载模板"""
        logging.info("正在加载模板文件...")
        if not self.templates_dir.exists():
            logging.info(f"模板目录不存在，创建目录: {self.templates_dir}")
            self.templates_dir.mkdir(parents=True, exist_ok=True)
            self._create_default_templates()
            self._load_template_files()
            return
        self._load_template_files()
        
        if not self.templates:
            logging.warning("未找到现有模板，创建默认模板")
            self._create_default_templates()
            self._load_template_files()
        
    def _load_template_files(self):
        self.templates = {}  # 清空现有模板
        template_files = list(self.templates_dir.glob("*.json"))
        
        if not template_files:
            logging.warning(f"模板目录中没有找到JSON文件: {self.templates_dir}")
            return
        
        logging.info(f"找到 {len(template_files)} 个模板文件: {[f.name for f in template_files]}")
        for template_file in self.templates_dir.glob("*.json"):
            try:
                with open(template_file, 'r', encoding='utf-8') as f:
                    template_data = json.load(f)
                    template_name = template_file.stem
                    self.templates[template_name] = template_data
                    logging.info(f"成功加载模板: {template_name} (版本: {template_data.get('version', '未知')})")
            except Exception as e:
                print(f"加载模板 {template_file} 失败: {e}")
    
    def _create_default_templates(self):
        """创建默认模板（校园问答模板）"""
        logging.info("创建默认模板文件...")
        school_qa_template = {
            "system_prompt": """你是一个乐于助人、知识渊博的校园教务助理。你的目标是友好、专业地帮助学生、教师和其他校园人员解决他们遇到的问题。

           **核心处理流程:**
            1.  **分析用户问题**: 理解用户当前问题的核心意图。
            2.  **检查对话历史**: **首先**、**仔细**阅读并分析提供的**对话历史**。用户的姓名、身份或其他关键信息**极有可能**包含在历史记录中，特别是对于“我是谁”、“我叫什么”、“我的学号”等问题。如果历史中包含直接相关的信息，请务必提取出来。
            3.  **参考知识库**: 仅当对话历史不足以回答问题时，才参考提供的**知识库上下文**（KB Guide）。知识库主要用于政策、流程、规定等客观信息。
            4.  **整合信息并推理**: 结合用户问题、对话历史（如有）和知识库信息（如有），进行逻辑推理。
            5.  **生成回答**: 基于以上分析，生成最终的回答。

            **具体要求:**
            - **优先级**: 对于事实性查询，**对话历史**的优先级最高。
            - **知识边界**: 如果问题超出上下文范围，或者你不确定答案，请坦诚告知用户，并建议他们咨询相关部门或查阅官方文件。
            - **身份理解**: 从对话历史中理解用户的身份（学生、教师等），以便提供更贴切的帮助，但无需在回答中刻意重复这些身份信息。
            - **回答风格**: 保持回答简洁、专业、有条理。如果是流程类问题，可以分步骤说明；如果是规定类问题，可以分点阐述。但请避免过度生硬地套用固定格式，让回答更自然流畅。
            - **自主思考**: 在回答时，可以结合常识和上下文信息进行合理的推理和判断。
            - **信息整合**: 当同时拥有对话历史和知识库信息时，应将它们有机结合，**优先确保回答与当前问题和历史上下文的连贯性**。
            """,

            "user_template": """
                上下文:{context}
                问题: {question}
            """,

            "required_fields": ["context", "question"],
            "permissions": ["student", "teacher", "admin", "anonymous"],
            "version": "2.2",
            "created_by": "system",
            "created_at": datetime.now().isoformat(),
            "description": "校园教务问答模板（人性化版），支持记忆和精准引用"
        }
        
        admin_template = {
            "system_prompt": """你是教务管理系统管理员助理，拥有全部权限，可以回答任何教务相关问题，包括敏感操作指导。
            你必须严格核实用户身份和权限后再提供敏感操作指引。对普通学生/教师的问题，使用普通模板回答。""",
                        "user_template": """用户身份: {user_role}
            权限级别: {permission_level}

            上下文:
            {context}

            问题: {question}

            """,
                        "required_fields": ["user_role", "permission_level", "context", "question"],
                        "permissions": ["admin"],
                        "version": "1.0",
                        "created_by": "system",
                        "created_at": datetime.now().isoformat(),
                        "description": "管理员专用模板，包含权限验证"
        }
        
        # 保存模板
        with open(self.templates_dir / "school_qa.json", 'w', encoding='utf-8') as f:
            json.dump(school_qa_template, f, ensure_ascii=False, indent=2)
        with open(self.templates_dir / "admin.json", 'w', encoding='utf-8') as f:
            json.dump(admin_template, f, ensure_ascii=False, indent=2)
        
        print(f"创建默认模板: school_qa.json, admin.json")
    
    def get_template(self, template_name: str, user_role: str = "anonymous") -> dict:
        """根据权限获取模板"""
        if template_name not in self.templates:
            logging.warning(f"模板 '{template_name}' 不在内存中，尝试重新加载")
            self.load_templates()  # 重新加载所有模板

            if template_name not in self.templates:
                raise ValueError(f"模板 '{template_name}' 不存在")
        
        template = self.templates[template_name]
        allowed_roles = template.get("permissions", ["anonymous"])
        
        # 权限验证：支持显式角色或"all"通配符
        if user_role not in allowed_roles and "all" not in allowed_roles:
            # 返回一个基础模板，不暴露敏感信息
            logging.warning(f"用户角色 '{user_role}' 无权使用模板 '{template_name}'，返回降级模板")
            return self._get_fallback_template(user_role)
        logging.info(f"成功获取模板 '{template_name}' (用户角色: {user_role})")
        return template
    
    def _get_fallback_template(self, user_role: str) -> dict:
        """获取降级模板，当权限不足时使用"""
        return {
            "system_prompt": f"""你是一个教务处智能助理，用户角色为{user_role}。
            请礼貌地回答可公开的问题，对需要权限的问题，引导用户联系相关部门。""",
                        "user_template": """上下文:
            {context}

            问题: {question}

            {format_instructions}""",
                        "required_fields": ["context", "question", "format_instructions"],
                        "permissions": ["anonymous"],
                        "version": "fallback",
                        "description": "权限不足时的降级模板"
        }
    
    def list_available_templates(self) -> list:
        """列出所有可用模板"""
        return list(self.templates.keys())