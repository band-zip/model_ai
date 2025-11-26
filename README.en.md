# RAG for Student Guidelines QA

## Directory Structure
- src/: Python source code
- models/: Storage for models, vector databases, and long-term memory
- data/: Input data
- outputs/: Output results

## Dependencies
- Python 3.10+
- langchain, chroma, ollama, modelscope

## Script Descriptions
- run_retrieval.sh: Build the retrieval system
- infer_qa.sh: Execute QA and output JSON

## Models
- Embedding: damo/nlp_gte_sentence-embedding_chinese-base
- LLM: qwen3-vl:8b (via Ollama)