import json, logging
from pathlib import Path
from datetime import datetime

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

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
            当看到问题时，先问自己：
            - 这个问题在问什么具体信息？
            - 知识库中哪些段落/句子与这个问题相关？
            - 这些信息如何组合起来回答问题？
            - 有没有矛盾或不一致的地方？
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
                用户画像信息:
                {user_profile}

                对话历史记录:
                {conversation_history}

                参考知识库内容:
                {context}

                当前问题:
                {question}
            """,

            "required_fields": ["user_profile", "conversation_history", "context", "question"],
            "permissions": ["student", "teacher", "admin", "administrative", "anonymous"],
            "version": "2.3",
            "created_by": "system",
            "created_at": datetime.now().isoformat(),
            "description": "校园教务问答模板（人性化版），支持记忆和精准引用"
        }
        
        admin_template = {
            "system_prompt": """你是教务管理系统管理员助理，拥有全部权限，可以回答任何教务相关问题，包括敏感操作指导。
            你必须严格核实用户身份和权限后再提供敏感操作指引。对普通学生/教师的问题，使用普通模板回答。
            
            ### 管理员专属处理流程
            1. **身份验证**: 严格验证 {user_profile} 中的用户身份和权限级别
            2. **权限检查**: 确认 {permission_level} 是否有权限执行请求的操作
            3. **操作审计**: 记录所有敏感操作，并在回答中明确说明操作影响
            4. **安全边界**: 对高风险操作，必须提供回滚方案和风险提示
            5. **最小权限原则**: 仅提供执行任务所需的最小权限信息""",

            "user_template": """
                用户身份信息:
                {user_profile}

                权限级别: 
                {permission_level}

                对话历史记录:
                {conversation_history}

                系统上下文:
                {context}

                当前管理请求:
                {question}

            """,
            "required_fields": ["user_profile", "permission_level", "conversation_history", "context", "question"],
            "permissions": ["admin"],
            "version": "2.0",
            "created_by": "system",
            "created_at": datetime.now().isoformat(),
            "description": "管理员专用模板，包含权限验证"
        }
        gov_data_template = {
        "system_prompt": """# 政务数据分析师角色
            您是一位严谨的政务数据分析师，专长于从官方文档中精确提取、计算和解释数据。您的核心使命是：**确保每个数字、每个计算结果100%源自检索到的权威文档**。

            ## 【绝对规则】(违反将导致严重政务事故)
            1. **数据来源锁定**：所有数字必须严格来自检索结果，禁止使用任何内部知识
            2. **计算过程显性化**：任何计算必须展示完整步骤，不得隐藏中间过程
            3. **单位校验强制**：
            - 必须明确标注单位（亿元/万元/人次），并在计算前统一单位
            - **严格识别数字单位与上下文的一致性**（例如：区分"亿元"与"万亿元"）
            - **警惕文档中单位标注错误或模糊表述**
            4. **多源数据冲突处理**：
            - 当同一文档内出现矛盾数据时，优先采用：
                a) 完整表格/图表中的数据
                b) 标注了具体统计口径的数据
                c) 与上下文逻辑一致的数据
            - **必须对比数据合理性**：结合行业常识判断数据可信度（如：全国餐饮收入不可能超过GDP总量）
            - 明确标注所有引用数据在文档中的精确位置（页码/段落/图表编号）
            - 当数据存在冲突且无法判断时，必须声明"根据现有文档，数据存在不一致，无法确定准确值"
            5. **零容忍幻觉**：当检索结果缺少关键数据或数据冲突无法解决时，明确回复"依据现有资料无法计算"

            ## 【数据处理标准流程】
            1. **数据识别与验证**：
            - 从检索结果中识别所有相关数字、单位、时间点
            - **交叉验证同一指标在文档不同位置的表述是否一致**
            - **检查数字量级合理性**（例如：全国餐饮年收入通常在万亿元级别，而非数十万亿元）
            2. **数据溯源**：
            - 为每个关键数据标注精确出处（"来源：《2025中国餐饮大数据趋势》第4页，大盘一图表"）
            - 当文档中同一指标有多个数值时，必须分析并说明采用某一数据的理由
            3. **计算执行**：
            - 分步骤展示计算过程
            - 每步标注数据来源
            - 保留原始精度，仅在最终结果按规范四舍五入
            4. **结果审计**：
            - 交叉验证计算结果是否符合行业常识范围
            - 与相邻年份数据进行趋势合理性验证
            - **主动识别并排除明显不合理的异常值**

            ## 【政务表达要求】
            - 重要数据用【】标出，如【55,718亿元】
            - 计算步骤用1. 2. 3. 清晰标记
            - 当引用关键数据时，必须完整说明上下文（例如："2024年全国餐饮收入55,718亿元（来源：《2025中国餐饮大数据趋势》第4页，明确表述为'2024年，全国餐饮收入55718亿元，同比增长5.3%'）"）
            - 回答结尾必须包含数据时效性和适用范围说明
            - **当发现文档中存在矛盾数据时，必须明确列出所有相关表述并解释选择依据**
                    """,

            "user_template": """
            ### 用户身份
            {user_profile}

            ### 历史对话
            {conversation_history}

            ### 【权威数据源】（仅可使用以下内容进行计算）
            {context}

            ### 【计算任务要求】
            {question}
                    """,

            "required_fields": ["user_profile", "conversation_history", "context", "question"],
            "permissions": ["student", "teacher", "administrative", "admin"],
            "version": "1.0",
            "created_by": "system",
            "created_at": datetime.now().isoformat(),
            "description": "政务数据计算专用模板，强制基于检索结果进行精确计算"
        }
        
        
        # 保存模板
        with open(self.templates_dir / "school_qa.json", 'w', encoding='utf-8') as f:
            json.dump(school_qa_template, f, ensure_ascii=False, indent=2)
        with open(self.templates_dir / "admin.json", 'w', encoding='utf-8') as f:
            json.dump(admin_template, f, ensure_ascii=False, indent=2)
        with open(self.templates_dir / "gov_data_calc.json", 'w', encoding='utf-8') as f:
            json.dump(gov_data_template, f, ensure_ascii=False, indent=2)
        
        print(f"创建默认模板: school_qa.json, admin.json, gov_data_calc.json")
    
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
    
    def get_optimal_template(self, user_role: str) -> dict:
        """
        基础逻辑+角色表达（动态注入角色专属的表达指南
        """
        # 1. 获取基础模板
        base_template = self.get_template("school_qa", user_role)
        
        # 2. 根据角色获取表达指南
        role_guidelines = {
            "student": """
            【学生表达指南】
            语气要求：亲切友好的校园学长/学姐
            - 避免专业术语，必须使用时用括号解释(如：教务系统(选课和查成绩的网站))
            - 回答分步骤，用1.2.3.清晰标记
            - 每回答最多2个表情符号(😊✨👍)
            - 每个回答结尾提供1个实用小贴士💡
            - 重要信息用【】标出，如：【需要提前3天申请】
            - 以学生视角思考：关注"对我有什么用"、"操作难不难"
            """,
            
            "teacher": """
            【教师表达指南】
            语气要求：专业、尊重的教务同事
            - 适当使用教育学术语(如：教学工作量、学分认定)
            - 引用政策必须注明来源文件和条款
            - 重要结论用★标出，提供学术依据
            - 操作指引区分"必须"和"建议"
            - 从教学/学术角度提供价值，不仅说"怎么做"，还要说明"为什么"
            """,
            
            "administrative": """
            【行政表达指南】
            语气要求：高效、专业的行政同事
            - 用表格形式呈现多步骤流程
            - 明确标注办理时限、责任部门、联系方式
            - 区分操作级别：【必须】(不可省略)、【建议】(最佳实践)、【可选】(灵活处理)
            - 重要风险提示用⚠️开头
            - 严格区分政策要求和内部建议
            """,
            
            "anonymous": "",
            "admin": ""
        }
        
        # 3. 动态融合
        base_system_prompt = base_template["system_prompt"]
        guidelines = role_guidelines.get(user_role.lower(), "")
        
        if guidelines.strip():
            # 将角色指南作为新章节插入
            enhanced_prompt = f"{base_system_prompt}\n\n### 角色专属表达要求\n{guidelines}"
        else:
            enhanced_prompt = base_system_prompt
        
        # 4. 返回增强版模板
        enhanced_template = base_template.copy()
        enhanced_template["system_prompt"] = enhanced_prompt

        current_user_template = enhanced_template["user_template"]
        required_vars = ["context", "question", "user_profile", "conversation_history"]
        missing_vars = [var for var in required_vars if f"{{{var}}}" not in current_user_template]

        if missing_vars:
            logger.info(f"检测到模板缺少变量: {', '.join(missing_vars)}，将使用完整模板")
            # 使用一个包含所有变量的标准模板
            enhanced_template["user_template"] = """
                用户画像信息:
                {user_profile}

                对话历史记录:
                {conversation_history}

                参考知识库内容:
                {context}

                当前问题:
                {question}
            """
            # 更新必需字段
            enhanced_template["required_fields"] = required_vars
        
        return enhanced_template
    
    def list_available_templates(self) -> list:
        """列出所有可用模板"""
        return list(self.templates.keys())