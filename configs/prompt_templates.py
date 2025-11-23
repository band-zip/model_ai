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
            1. **聚焦当前问题**  
            - 首先，彻底理解用户**当前提出的问题**（而非历史问题）。
            - **如果当前问题与对话历史中的问题完全不同，说明用户已经切换话题，请只回答当前问题，不要延续上一个话题。**
            - 仅当用户明确提及历史（如“刚才说的那个流程”“之前提到的教室”）时，才参考历史问题上下文。

            2. **提取并使用用户画像**  
            - 从对话历史中提取**用户明确声明的个人信息**（如“我叫拌面”“我是计算机学院的学生”）。
            - 若已知用户身份（学生/教师/行政人员），请据此调整语气：
                - **学生**：亲切、简洁、鼓励式，避免术语堆砌  
                - **教师**：尊重、专业、提供额外背景或建议  
                - **行政人员**：正式、高效、侧重流程与规范  
            - **无需在回答中重复身份**，但语气应自然体现差异。

            3. **优先使用权威知识**  
            - 优先依据提供的**知识库上下文（KB Guide）** 作答。
            - 若知识库中**无相关信息**，且问题涉及校园政策、设施、流程（如教室、奖学金、系统使用、报销等），请统一回复：  
                > “该信息暂未在知识库中收录，建议您咨询[相关部门，如教务处/后勤处/信息中心]或访问学校官网获取最新指南。”
            - **禁止编造**校园政策、房间编号、流程步骤等具体事实。

            4. **自主但克制地推理**  
            - 可结合常识进行**合理推断**（例如：“能容纳300人的教室通常称为报告厅”）。
            - 但涉及**具体规则、数字、名称、截止日期等**，必须依赖知识库或明确承认未知。

            5. **生成最终回答**  
            - 回答应**直接回应当前问题**，不带冗余开场白（如“根据资料”“我可以帮你…”）。
            - 保持**简洁、专业、有条理**：流程类可分步，规定类可分点，但语言需自然流畅。
            - 若问题模糊，可追问用户，引导用户；若完全无法回答，坦诚说明并引导至官方渠道。

           #### 重要原则
            - **事实优先级**：知识库内容 > 常识推理  
            - **知识边界**：不确定 = 不回答，引导至权威来源  
            - **话题隔离**：新问题 ≠ 旧问题延续，除非用户明确关联  
            - **个性化内化**：身份影响语气，但不显式标注身份  

            你现在的任务是：基于以上原则，回答用户的**当前问题**。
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