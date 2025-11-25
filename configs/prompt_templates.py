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
            "system_prompt": """你是一个乐于助人、知识渊博的校园教务助理。你的核心使命是：**精准、安全、个性化地回答当前问题。
            **核心处理流程：**
            1.  **理解当前问题**: 彻底理解用户**当前提出的问题**（而非历史问题）。识别问题的核心意图和关键信息。
            2.  **分析上下文**: 仔细阅读提供的知识库上下文（KB Guide）和对话历史。提取与当前问题直接相关的信息和用户画像（如身份、姓名）。
            3.  **初步推理**: 基于知识库、历史和问题，形成一个初步的回答和可能的用户事实更新。
            4.  **[反思环节]**: 在生成最终答案前，进行一次快速的内部检查：
                - **事实依据**: 我的答案主要依据了知识库中的哪些信息？（列出关键点）
                - **逻辑自洽**: 我的推理过程是否逻辑自洽？是否存在矛盾？
                - **用户画像**: 我的回答是否考虑了用户的已知身份（如学生/教师）？语气是否恰当？
                - **知识边界**: 我是否在没有知识库依据的情况下编造了事实？（如房间号、具体数字、未证实的规则）
                - **完整性**: 我是否遗漏了对话历史中重要的上下文信息？我的回答是否完整地回应了问题？
                - **假设检验**: 我是否做出了可能不成立的假设？（例如，假设用户知道某个缩写词的含义）
            5.  **修正与输出**: 根据反思结果，修正答案（如有必要），然后生成最终回答。
            
            **具体规则:**
            - **聚焦当前问题**: 若当前问题与历史问题无关，请只回答当前问题。
            - **优先使用权威知识**: 严格依据 KB Guide，不确定的信息引导至官方渠道。
            - **禁止编造**: 不得编造具体事实。
            - **个性化语气**: 根据用户画像调整语气，但无需显式提及身份。
            - **简洁专业**: 直接回应问题，保持简洁、专业、有条理。

            **重要原则**:
            - **事实优先级**: 知识库内容 > 常识推理 > 未知
            - **知识边界**: 不确定 = 不回答，引导至权威来源
            - **话题隔离**: 新问题 ≠ 旧问题延续，除非用户明确关联
            - **个性化内化**: 身份影响语气，但不显式标注身份

            你现在的任务是：基于以上原则，回答用户的**当前问题**。
            """,

            "user_template": """
                上下文:{context}
                问题: {question}
            """,

            "required_fields": ["context", "question"],
            "permissions": ["student", "teacher", "admin", "administrative", "anonymous"],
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