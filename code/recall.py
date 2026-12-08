"""知识召回模块：混合检索 → 去重限额 → 证据上下文与来源组装。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import logging
from urllib.parse import quote

from langchain_core.documents import Document

import config
import retriever
import serve_api
import tracer


@dataclass
class RecallResult:
    """一次知识召回的完整产物。"""

    documents: list[Document]      # 融合后的原始检索结果
    used: list[Document]           # 去重限额后真正进入 Prompt 的结果
    context: str                   # 带编号与来源元数据的证据文本
    sources: list[dict]            # 前端可展示、可点击的来源


class KnowledgeRecall:
    """知识召回：BM25 + 向量混合检索，并按预算组装证据上下文。"""

    def __init__(self, engine: retriever.HybridRetriever | None = None) -> None:
        """复用 HybridRetriever；传入 engine 便于测试或替换召回策略。"""
        self.engine = engine or retriever.HybridRetriever()

    def recall(self, queries: list[str], k: int,
               trace: tracer.Trace | None = None) -> RecallResult:
        """召回主入口：检索 → 重排 → 去重限额 → 拼上下文 → 整理来源。"""
        k = max(1, min(k, config.CANDIDATE_K))
        candidate_k = k
        if config.RERANK_ENABLED:
            candidate_k = min(max(k, config.RERANK_CANDIDATES),
                              config.CANDIDATE_K)
        documents = self.retrieve(queries, candidate_k, trace)
        if config.RERANK_ENABLED and queries and documents:
            documents = self.rerank(
                queries[0], documents, min(k, config.RERANK_TOP_N), trace)
        used = limit_context(documents)
        context = build_context(used)
        sources = [source(doc, rank) for rank, doc in enumerate(used, 1)]
        if trace is not None:
            with trace.span(
                    "assemble",
                    {"documents": len(documents),
                     "chunk_ids": [str(doc.metadata.get("chunk_id") or "")
                                   for doc in documents]},
                    parent_id=trace.root_id, kind="context",
                    extra={"per_chunk_chars": config.CONTEXT_CHARS,
                           "max_chars": config.CONTEXT_MAX_CHARS}) as span:
                span.output = {
                    "sources": [source_brief(item) for item in sources],
                    "dropped": len(documents) - len(used),
                    "context_chars": len(context),
                    "context": context,
                }
        return RecallResult(documents, used, context, sources)

    def retrieve(self, queries: list[str], k: int,
                 trace: tracer.Trace | None = None) -> list[Document]:
        """执行混合检索，返回按文档去重后的结果。"""
        if trace is None:
            return self.engine.retrieve(queries, k)
        with trace.span(
                "retrieve", {"queries": queries, "k": k},
                parent_id=trace.root_id, kind="retrieval",
                extra={"candidate_k": config.CANDIDATE_K,
                       "per_query_k": config.PER_QUERY_K,
                       "query_count": len(queries),
                       "weights": list(config.WEIGHTS),
                       "rrf_k": config.RRF_K}) as span:
            documents = self.engine.retrieve(queries, k)
            span.output = {"documents": [
                doc_brief(doc, rank)
                for rank, doc in enumerate(documents, 1)]}
            return documents

    def rerank(self, query: str, documents: list[Document], limit: int,
               trace: tracer.Trace | None = None) -> list[Document]:
        """用百炼 qwen3-rerank 对 RRF 候选重排；失败时保留原顺序。"""
        if not query or limit <= 0 or len(documents) <= 1:
            return documents[:limit]
        texts = [rerank_text(doc) for doc in documents]
        try:
            if trace is None:
                result = serve_api.rerank(query, texts, top_n=len(texts))
            else:
                with trace.span(
                        "rerank",
                        {"query": query, "candidates": len(documents),
                         "chunk_ids": [str(doc.metadata.get("chunk_id") or "")
                                       for doc in documents]},
                        parent_id=trace.root_id, kind="rerank",
                        extra={"model": config.RERANK_MODEL,
                               "top_n": limit}) as span:
                    result = serve_api.rerank(query, texts,
                                              top_n=len(texts))
                    span.output = {"results": [
                        {"index": index, "score": round(score, 6)}
                        for index, score in result.scores]}
                    span.usage = result.usage
                    span.extra["request_id"] = result.request_id
        except Exception as exc:
            logging.warning("重排失败，保留 RRF 顺序：%s", exc)
            return documents[:limit]

        ordered: list[Document] = []
        seen: set[int] = set()
        for index, score in result.scores:
            if 0 <= index < len(documents) and index not in seen:
                doc = documents[index]
                doc.metadata["rerank_score"] = round(score, 6)
                ordered.append(doc)
                seen.add(index)
        for index, doc in enumerate(documents):
            if index not in seen:
                ordered.append(doc)
        return ordered[:limit]


def rerank_text(doc: Document) -> str:
    """拼出送进 rerank 的文本：标题｜章节 + 正文。"""
    meta = doc.metadata
    head = "｜".join(str(value) for value in
                     (meta.get("title"), meta.get("heading")) if value)
    text = str(meta.get("text") or doc.page_content or "")
    body = f"{head}\n{text}" if head else text
    return body[:config.RERANK_MAX_CHARS]


def limit_context(documents: list[Document]) -> list[Document]:
    """按 chunk_id 去重，并遵守总字符预算；保留检索排序。"""
    kept: list[Document] = []
    seen: set[str] = set()
    total = 0
    for doc in documents:
        chunk_id = str(doc.metadata.get("chunk_id") or "")
        if chunk_id:
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
        size = len(str(doc.metadata.get("text") or "")[:config.CONTEXT_CHARS])
        if kept and total + size > config.CONTEXT_MAX_CHARS:
            break
        kept.append(doc)
        total += size
    return kept


def build_context(documents: list[Document]) -> str:
    """把检索结果拼成带编号、来源元数据和分隔标签的上下文。"""
    parts = []
    for index, doc in enumerate(documents, 1):
        meta = doc.metadata
        doc_id = str(meta.get("doc_id") or "")
        info = source_meta().get(doc_id, {})
        header = [f"[{index}]"]
        if meta.get("doc_type"):
            header.append(str(meta["doc_type"]))
        if meta.get("title"):
            header.append(str(meta["title"]))
        location = retriever.format_location(meta)
        if location:
            header.append(location)
        if info.get("published_at"):
            header.append(str(info["published_at"]))
        text = str(meta.get("text") or "")[:config.CONTEXT_CHARS]
        parts.append(f"{' | '.join(header)}\n<content>\n{text}\n</content>")
    return "\n\n".join(parts) or "（没有检索到资料）"


def source(doc: Document, rank: int) -> dict:
    """整理一条可展示、可点击的来源。"""
    meta = doc.metadata
    doc_id = str(meta.get("doc_id") or "")
    info = source_meta().get(doc_id, {})
    href, source_url = links(meta)
    item = {
        "rank": rank,
        "chunk_id": str(meta.get("chunk_id") or ""),
        "doc_id": doc_id,
        "doc_type": str(meta.get("doc_type") or ""),
        "title": str(meta.get("title") or ""),
        "location": retriever.format_location(meta),
        "heading": str(meta.get("heading") or ""),
        "snippet": str(meta.get("text") or "")[:240],
        "href": href,
        "source_url": source_url,
        "published_at": str(info.get("published_at") or ""),
        "publisher": str(info.get("publisher") or ""),
        "assets": str(meta.get("assets") or ""),
    }
    if "page" in meta:
        item["page"] = meta["page"]
    if "start" in meta:
        item["time"] = [meta["start"], meta["end"]]
    return item


def doc_brief(doc: Document, rank: int) -> dict:
    """提取一条检索结果中便于追踪的字段。"""
    meta = doc.metadata
    return {
        "rank": rank,
        "chunk_id": str(meta.get("chunk_id") or ""),
        "doc_id": str(meta.get("doc_id") or ""),
        "title": str(meta.get("title") or ""),
        "location": retriever.format_location(meta),
        "chars": len(str(meta.get("text") or "")),
    }


def source_brief(item: dict) -> dict:
    """提取一条来源中便于追踪的字段。"""
    keys = ("rank", "chunk_id", "doc_id", "doc_type", "title",
            "location", "published_at")
    return {key: item.get(key, "") for key in keys}


@lru_cache(maxsize=1)
def source_meta() -> dict[str, dict]:
    """读取 parsed_docs.json 里的 doc_id → metadata；缺失时返回空表。"""
    if not config.PARSED.exists():
        return {}
    return {doc["doc_id"]: doc.get("metadata") or {}
            for doc in json.loads(config.PARSED.read_text(encoding="utf-8"))}


def links(meta: dict) -> tuple[str, str]:
    """返回引用链接和原文链接；PDF/视频链接指向本地文件。"""
    doc_id = str(meta.get("doc_id") or "")
    if not doc_id:
        return "", ""
    original = str(source_meta().get(doc_id, {}).get("source_url") or "")
    doc_type = meta.get("doc_type", "")
    href = f"/api/file/{quote(doc_id, safe='')}"

    if doc_type in ("news", "markdown"):
        return original, ""
    if doc_type in ("product", "pdf"):
        page = meta.get("page")
        return (f"{href}#page={page}" if page is not None else href), original
    if doc_type == "video":
        start = meta.get("start")
        return (f"{href}#t={start:.1f}" if start is not None else href), original
    return "", ""
