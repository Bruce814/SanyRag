"""三一重工 RAG 问答 Web 服务：流式问答与引用文件跳转。"""

from __future__ import annotations

from functools import lru_cache
import json
import logging
import mimetypes
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

import agent
import config3
import store
import tracer

WEB_DIR = config.ROOT / "web"
app = FastAPI(title="三一重工 RAG 问答")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
app.mount("/hds2-icon-assets",
          StaticFiles(directory=WEB_DIR / "hds2-icon-assets"),
          name="hds2-icons")
_agent: agent.RAGAgent | None = None
_store = store.ChatStore()


class HistoryMessage(BaseModel):
    """一条历史消息。"""

    role: str
    content: str


class AskRequest(BaseModel):
    """问答请求，可带多轮历史。"""

    question: str
    k: int = 5
    history: list[HistoryMessage] = Field(default_factory=list)


def get_agent() -> agent.RAGAgent:
    """懒加载检索器，避免启动时就调用嵌入接口。"""
    global _agent
    if _agent is None:
        _agent = agent.RAGAgent()
    return _agent


@lru_cache(maxsize=1)
def _source_paths() -> dict[str, str]:
    """读取 doc_id → 本地源文件路径的映射。"""
    if not config.PARSED.exists():
        return {}
    return {doc["doc_id"]: doc.get("source_path", "")
            for doc in json.loads(config.PARSED.read_text(encoding="utf-8"))}


@app.get("/")
def index() -> FileResponse:
    """返回前端页面。"""
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/chat")
def chat_history() -> dict:
    """返回 Session.json 里保存的对话。"""
    return {"messages": _store.load()}


@app.delete("/api/chat")
def clear_chat() -> dict:
    """清空 Session.json 里的对话。"""
    _store.clear()
    return {"messages": []}


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    """非流式检索并返回回答与来源。"""
    question = request.question.strip()
    if not question:
        return {"error": "请输入问题"}
    try:
        result = get_agent().answer(
            question, min(max(request.k, 1), 10),
            [m.model_dump() for m in request.history])
        _save_turn(question, result)
        return result
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


@app.post("/api/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    """流式返回 meta / delta / done 事件（NDJSON）。"""
    question = request.question.strip()
    history = [m.model_dump() for m in request.history]

    def events():
        """把 Agent 事件编码成一行一个 JSON。"""
        if not question:
            yield _line({"event": "error", "error": "请输入问题"})
            return
        try:
            for event in get_agent().run(
                    question, min(max(request.k, 1), 10), history):
                if event["event"] == "done":
                    _save_turn(question, event["result"])
                yield _line(event)
        except Exception as exc:
            yield _line({"event": "error",
                         "error": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/api/trace/{trace_id}")
def trace_detail(trace_id: str) -> dict:
    """返回落盘的单条执行轨迹，供前端回看节点耗时、输出与 Token。"""
    records = tracer.TraceStore(config.TRACE_FILE).load(trace_id, limit=1)
    if not records:
        raise HTTPException(status_code=404, detail="轨迹不存在或已清理")
    return records[0]


@app.get("/api/file/{doc_id}")
def file(doc_id: str) -> FileResponse:
    """返回引用对应的本地 PDF 或视频，供前端按页/时间跳转。"""
    source = _source_paths().get(doc_id)
    if not source:
        raise HTTPException(status_code=404, detail="文档不存在")
    path = Path(config.ROOT / source)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=media_type)


def _save_turn(question: str, result: dict) -> None:
    """保存一轮问答，失败只记录日志，不影响回答。"""
    if "error" in result:
        return
    try:
        _store.append_turn(question, result)
    except Exception as exc:
        logging.warning("对话保存失败：%s", exc)


def _line(data: dict) -> str:
    """把事件序列化成一行 NDJSON。"""
    return json.dumps(data, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
