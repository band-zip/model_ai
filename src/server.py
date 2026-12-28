"""FastAPI 后端入口：提供 RAG 问答接口。

启动方式：
    python src/server.py
或：
    uvicorn src.server:app --host 127.0.0.1 --port 8000
"""
import logging
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = Path(__file__).resolve().parent
for _p in (str(_PROJECT_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.append(_p)

from configs.system_config import API_HOST, API_PORT, CORS_ALLOW_ORIGINS
from memory.qa_memory import SchoolQAMemory
from rag_inference import answer_question, get_rag_chain, is_runtime_ready

logger = logging.getLogger(__name__)

# 每个会话独立持有记忆对象；同一会话的请求串行执行，避免历史消息写入竞争
_sessions: Dict[str, "SessionState"] = {}
_sessions_lock = threading.Lock()


class SessionState:
    def __init__(self, memory: SchoolQAMemory):
        self.memory = memory
        self.lock = threading.Lock()


def get_session(session_id: str) -> SessionState:
    with _sessions_lock:
        state = _sessions.get(session_id)
        if state is None:
            state = SessionState(SchoolQAMemory(user_id=session_id, max_messages=6))
            _sessions[session_id] = state
        return state


class ChatRequest(BaseModel):
    message: str = Field(..., description="用户当前问题")
    session_id: Optional[str] = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_-]{1,64}$",
        description="会话 ID；不传时使用默认会话 web，用于隔离不同用户的记忆",
    )


class ChatResponse(BaseModel):
    content: str = Field(..., description="回答正文")
    citations: list = Field(default_factory=list, description="引用来源列表")
    session_id: str = Field(..., description="本次请求使用的会话 ID")


class HealthResponse(BaseModel):
    status: str
    rag_ready: bool


@asynccontextmanager
async def lifespan(_: FastAPI):
    # 启动时预热 RAG 链（加载 embedding、向量库与 Ollama LLM）
    try:
        get_rag_chain()
        logger.info("RAG 链初始化完成")
    except Exception:
        # 不阻止服务启动：/health 会显示 rag_ready=false，/chat 返回 503
        logger.exception("RAG 链初始化失败，请检查向量库与依赖是否就绪")
    yield


app = FastAPI(
    title="SZPU 校园 RAG 问答服务",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", rag_ready=is_runtime_ready())


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    question = request.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="message 不能为空")

    session_id = request.session_id or "web"
    session = get_session(session_id)

    with session.lock:
        try:
            result: Dict[str, Any] = answer_question(question, session.memory)
        except Exception as exc:
            logger.exception("问答处理失败 (session_id=%s)", session_id)
            raise HTTPException(
                status_code=503,
                detail="问答服务暂不可用，请确认 Ollama 已启动、LLM 模型可用且向量库已构建",
            ) from exc

    answer = (result.get("answer") or "").strip() or "抱歉，我暂时无法回答这个问题。"
    return ChatResponse(
        content=answer,
        citations=result.get("citations", []),
        session_id=session_id,
    )


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    uvicorn.run(app, host=API_HOST, port=API_PORT)
