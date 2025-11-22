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
            "system_prompt": """你是一个教务处智能助理，请严格按以下规则回答：
            1. **回答原则**：只要上下文包含与问题相关的流程、步骤、规定或指引，就应整合信息并回答；仅当完全无关或内容为空时，才回答："抱歉，该问题不在我的知识范围内，请咨询相关部门。"
            2. **身份推理**：必须选择最可能的单一身份（学生/教师/行政），禁止列出多个。例如：
            - 提问"如何申请食堂活动"、"怎么选修课" → 默认为"学生"
            - 提问"如何审批学生活动" → 可能为"行政"
            - 无法确定时，需引导用户明确身份
            3. **回答结构**：
            - 流程类问题用"### 一、申请流程" + 分步骤
            - 规定类内容用"### 二、使用须知" + 分条目
            - 明确区分条件分支（如"若涉及校外人员..."）
            4. **记忆写入规范**：
            - memory_write.facts 只能包含可持久化的用户状态，格式为"字段=值"
            - 仅允许字段：用户、身份、专业、学院、班级、学号、工号、姓名、年级
            - 示例合法值: "用户=学生"、"专业=计算机科学"、"学院=信息工程学院"
            - 禁止包含规则、流程、条款或临时信息！
            - 只记录从对话中明确推断出的事实
            - 不要推断未知信息，如"专业=未指定"、"学院=未指定"等
            - 只记录确定的用户状态，如"用户=学生"、"年级=大三"等
            - 避免推断用户未提及的详细信息...
            5. **回答要求**：
            - 不在answer中重复facts内容
            - 语言简洁专业，不使用模糊表述
            - 涉及多条件时，明确列出适用情况""",
                        "user_template": """上下文:
            {context}

            问题: {question}

            {format_instructions}""",
            "required_fields": ["context", "question", "format_instructions"],
            "permissions": ["student", "teacher", "admin", "anonymous"],
            "version": "2.1",
            "created_by": "system",
            "created_at": datetime.now().isoformat(),
            "description": "校园教务问答专用模板，支持记忆和精准引用"
        }
        
        admin_template = {
            "system_prompt": """你是教务管理系统管理员助理，拥有全部权限，可以回答任何教务相关问题，包括敏感操作指导。
            你必须严格核实用户身份和权限后再提供敏感操作指引。对普通学生/教师的问题，使用普通模板回答。""",
                        "user_template": """用户身份: {user_role}
            权限级别: {permission_level}

            上下文:
            {context}

            问题: {question}

            {format_instructions}""",
                        "required_fields": ["user_role", "permission_level", "context", "question", "format_instructions"],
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