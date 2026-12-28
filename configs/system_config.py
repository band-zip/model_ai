"""项目统一配置：模型、路径与服务地址。

可通过环境变量覆盖：
- OLLAMA_MODEL：Ollama 对话模型名（默认 qwen2.5:7b）
- OLLAMA_BASE_URL：Ollama 服务地址（默认 http://localhost:11434）
- API_HOST / API_PORT：FastAPI 监听地址与端口
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
CHROMA_PATH = MODELS_DIR / "chroma_db"
EMBEDDINGS_CACHE = MODELS_DIR / "embeddings"
DATA_DIR = PROJECT_ROOT / "data" / "basedata"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Embedding 模型（ModelScope）
EMBEDDING_MODEL_ID = "damo/nlp_gte_sentence-embedding_chinese-base"
EMBEDDING_MODEL_REVISION = "v1.0.0"
# 旧版 snapshot_download(cache_dir=...) 的目录布局
EMBEDDING_MODEL_DIRNAME = Path("damo") / "nlp_gte_sentence-embedding_chinese-base"
# 新版 modelscope_hub 的缓存布局：<cache_dir>/models/<owner>--<name>/snapshots/<revision>
EMBEDDING_MODEL_SNAPSHOT_DIRNAME = (
    Path("models")
    / f"{EMBEDDING_MODEL_ID.replace('/', '--')}"
    / "snapshots"
    / EMBEDDING_MODEL_REVISION
)


def resolve_embedding_model_dir(cache_dir: Path = EMBEDDINGS_CACHE) -> Path | None:
    """返回实际存在的 embedding 模型目录；新旧两种 ModelScope 缓存布局都支持。"""
    for candidate in (
        cache_dir / EMBEDDING_MODEL_DIRNAME,
        cache_dir / EMBEDDING_MODEL_SNAPSHOT_DIRNAME,
    ):
        if (candidate / "configuration.json").exists():
            return candidate
    return None


def ensure_embedding_model_dir(cache_dir: Path = EMBEDDINGS_CACHE) -> Path:
    """下载（如缺失）并返回 embedding 模型本地目录。"""
    existing = resolve_embedding_model_dir(cache_dir)
    if existing is not None:
        return existing

    cache_dir.mkdir(parents=True, exist_ok=True)
    # 直接指定 local_dir，避免不同 ModelScope 版本的缓存布局差异
    target_dir = cache_dir / EMBEDDING_MODEL_DIRNAME
    print("正在下载中文 embedding 模型...")
    from modelscope.hub.snapshot_download import snapshot_download

    snapshot_download(
        EMBEDDING_MODEL_ID,
        revision=EMBEDDING_MODEL_REVISION,
        local_dir=str(target_dir),
    )
    if not (target_dir / "configuration.json").exists():
        raise FileNotFoundError(f"Embedding 模型下载不完整，目录: {target_dir}")
    return target_dir

# LLM（Ollama）；默认使用纯文本模型，避免把视觉模型用于 RAG 文本问答
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# FastAPI 服务
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
CORS_ALLOW_ORIGINS = ["*"]

# Chroma 集合名
KB_COLLECTION = "kb_guide"
USER_FACTS_COLLECTION = "user_facts"
CONVERSATION_COLLECTION = "conversation_history"
