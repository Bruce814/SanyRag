"""前置检查与语义缓存：安全检查、负面情绪、恶意注入、常见问题命中。"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
import re

import config
import serve_api


_CATEGORY_RE = re.compile(
    r"\b(normal|chitchat|negative|unsafe|injection)\b", re.IGNORECASE)


@dataclass
class Precheck:
    """前置检查结果：类别、模型原始输出、调用信息和 Prompt。"""

    category: str
    raw: str = ""
    request_id: str = ""
    usage: dict = field(default_factory=dict)
    prompt: list[dict] = field(default_factory=list)


@dataclass
class CacheHit:
    """语义缓存命中结果。"""

    question: str
    answer: str
    score: float


def check(question: str) -> Precheck:
    """调用 LLM 判断问题类别；解析失败时按 normal 放行。"""
    messages = [
        {"role": "system", "content": config.PRECHECK_SYSTEM},
        {"role": "user", "content": f"用户问题：{question}"},
    ]
    result = serve_api.chat_result(
        messages, temperature=config.PRECHECK_TEMPERATURE)
    match = _CATEGORY_RE.search(result.text)
    category = match.group(1).lower() if match else "normal"
    return Precheck(category, result.text.strip(),
                    result.request_id, result.usage, messages)


def action(category: str) -> str:
    """返回前置检查类别对应的处理动作。"""
    return {
        "chitchat": "answer",
        "negative": "handoff",
        "unsafe": "refuse",
        "injection": "refuse",
    }.get(category, "answer")


def message(category: str) -> str:
    """返回前置检查拦截后的固定回复。"""
    return {
        "chitchat": config.CHITCHAT_ANSWER,
        "negative": config.NEGATIVE_ANSWER,
        "unsafe": config.UNSAFE_ANSWER,
        "injection": config.INJECTION_ANSWER,
    }.get(category, "")


class SemanticCache:
    """常见问题的进程内语义缓存，不依赖向量数据库。"""

    def __init__(self) -> None:
        """加载配置中的常见问题与答案。"""
        self.entries = list(config.CACHE_ENTRIES.items())
        self._vectors: list[list[float]] | None = None

    def lookup(self, question: str) -> CacheHit | None:
        """返回相似度达到阈值的缓存答案。"""
        if not self.entries:
            return None
        vectors = self._vectors or self._load()
        query = _embedder().embed_documents([question])[0]

        best_score, best_index = 0.0, -1
        for index, vector in enumerate(vectors):
            score = _cosine(query, vector)
            if score > best_score:
                best_score, best_index = score, index
        if best_index < 0 or best_score < config.CACHE_THRESHOLD:
            return None

        cache_question, answer = self.entries[best_index]
        return CacheHit(cache_question, answer, best_score)

    def _load(self) -> list[list[float]]:
        """懒加载缓存问题的向量。"""
        self._vectors = _embedder().embed_documents(
            [question for question, _ in self.entries])
        return self._vectors


@lru_cache(maxsize=1)
def _embedder() -> serve_api.DashScopeEmbeddings:
    """复用嵌入客户端。"""
    return serve_api.DashScopeEmbeddings()


def _cosine(left: list[float], right: list[float]) -> float:
    """计算两个向量的余弦相似度。"""
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(
        sum(b * b for b in right))
    return dot / norm if norm else 0.0
