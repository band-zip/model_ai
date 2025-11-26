# RAG for Student Guidelines QA

## 目录说明
- src/: Python 源码
- models/: 模型与向量库存储，以及长期记忆的存储
- data/: 输入数据
- outputs/: 输出结果

## 依赖
- Python 3.10+
- langchain, chroma, ollama, modelscope

## 脚本说明
- run_retrieval.sh: 构建检索系统
- infer_qa.sh: 执行问答并输出 JSON

## 模型
- Embedding: damo/nlp_gte_sentence-embedding_chinese-base
- LLM: qwen3-vl:8b (via Ollama)