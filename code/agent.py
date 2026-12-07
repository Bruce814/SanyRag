"""
编排链路：
    语义缓存检测 ┐
    意图路由     ├─ 三路并行 → 知识召回 → 可控流式生成 → 引用校验
    查询改写     ┘

- 意图路由（前置检查）是基于 LLM 的分类模块，与缓存检测、查询改写互不依赖，
  三者同时提交到线程池；缓存命中时短路返回，不再等待另外两路。
- 知识召回见 recall.py：BM25 + 向量混合检索、去重限额、证据上下文组装。
- 可控生成见 generation.py：证据约束 Prompt、流式吐字、协议解析、引用校验。
- 每个节点都会写入 Trace（输入、输出、耗时、Token）。
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path
import re

import config
import generation
import guard
import recall
import retriever
import serve_api
import tracer


@dataclass
class Prepared:
    """一次问答在生成前已经准备好的检索结果与消息。"""

    queries: list[str]
    sources: list[dict]
    messages: list[dict]
    category: str = "normal"
    trace: tracer.Trace = field(default_factory=tracer.Trace)

    @property
    def query(self) -> str:
        """返回主检索 query。"""
        return self.queries[0] if self.queries else ""


@dataclass
class Rewrite:
    """一次查询改写的 queries、原始输出、Prompt 与模型调用信息。"""

    queries: list[str]
    request_id: str = ""
    usage: dict = field(default_factory=dict)
    raw: str = ""
    prompt: list[dict] = field(default_factory=list)


def build(force: bool = False) -> int:
    """确保向量索引存在；解析和切块由 W6 的离线链路负责。"""
    index = retriever.ChunkIndex()
    existed = not force and index.count() > 0
    count = index.ensure(force=force)
    if not existed:
        print(f"  {count} 条向量 → {config.CHROMA_DIR}")
    return count


class RAGAgent:
    """多轮 RAG Agent：并行路由、知识召回、流式生成、引用校验与拒答。"""

    def __init__(self) -> None:
        """装配知识召回、可控生成与语义缓存。"""
        self.recall = recall.KnowledgeRecall()
        self.retriever = self.recall.engine        # 兼容旧调用
        self.generator = generation.ControlledGenerator()
        self.cache = guard.SemanticCache()

    def run(self, question: str, k: int = config.TOP_K,
            history: list[dict] | None = None) -> Iterator[dict]:
        """主入口：缓存 / 意图路由 / 改写三路并行，缓存命中直接返回。"""
        question = str(question or "").strip()
        history = _trim_history(history)
        trace = tracer.Trace()
        trace.input = {"question": question, "history": history, "k": k}
        trace.extra = {"chat_model": config.CHAT_MODEL,
                       "collection": config.COLLECTION,
                       "top_k": config.TOP_K}
        if not question:
            prepared = Prepared([], [], [], trace=trace)
            yield _meta(prepared, cached=False)
            yield from _reply_events(
                prepared, generation.Reply(
                    "UNSUPPORT", config.EMPTY_QUESTION_ANSWER, [],
                    [], action="clarify"))
            return

        precheck, rewrite, hit = self._dispatch(question, history, trace)

        if hit:
            prepared = Prepared([question], [], [], "cache", trace)
            yield _meta(prepared, cached=True)
            yield from _reply_events(
                prepared, generation.Reply(
                    "reply", hit.answer, [], [], cached=True))
            return

        prepared = self.assemble(question, k, history, precheck, rewrite,
                                 trace)
        yield _meta(prepared, cached=False)
        if prepared.category != "normal":
            yield from _reply_events(
                prepared, generation.Reply(
                    "UNSUPPORT", guard.message(prepared.category), [], [],
                    action=guard.action(prepared.category)))
            return
        if not prepared.sources:
            yield from _reply_events(
                prepared, generation.Reply(
                    "UNSUPPORT", config.NO_EVIDENCE_ANSWER, [], [],
                    action="clarify"))
            return
        yield from self.generate(prepared)

    def answer(self, question: str, k: int = config.TOP_K,
               history: list[dict] | None = None) -> dict:
        """非流式适配器：消费 run()，返回最终回答。"""
        for event in self.run(question, k, history):
            if event["event"] == "done":
                return event["result"]
        raise RuntimeError("Agent 没有返回 done 事件")

    def _dispatch(
            self, question: str, history: list[dict], trace: tracer.Trace
    ) -> tuple[guard.Precheck, Rewrite, guard.CacheHit | None]:
        """缓存检测、意图路由、查询改写三路并行；缓存命中即短路。"""
        pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="rag")
        try:
            with trace.span(
                    "dispatch",
                    {"question": question, "history_count": len(history)},
                    parent_id=trace.root_id, kind="parallel",
                    extra={"workers": 3,
                           "parallel": ["cache", "precheck", "rewrite"]},
            ) as span:
                cache_future = pool.submit(
                    self._cache_lookup, question, trace, span.span_id)
                intent_future = pool.submit(
                    self._route_intent, question, trace, span.span_id)
                rewrite_future = pool.submit(
                    self._rewrite_query, question, history, trace,
                    span.span_id)

                # 先看缓存：命中就省掉意图路由与改写的等待
                hit = cache_future.result()
                precheck = guard.Precheck("normal")
                rewrite = Rewrite([question])
                if hit is None:
                    precheck = intent_future.result()
                    rewrite = rewrite_future.result()
                span.output = {"cache_hit": bool(hit),
                               "category": precheck.category,
                               "queries": rewrite.queries}
        finally:
            # 缓存命中后不再等待推测任务；trace.freeze 会丢弃迟到的 Span
            pool.shutdown(wait=False, cancel_futures=True)
        return precheck, rewrite, hit

    def prepare(self, question: str, k: int,
                history: list[dict] | None) -> Prepared:
        """同步准备：意图路由与改写并行，再召回、组装上下文。"""
        question = str(question or "").strip()
        history = _trim_history(history)
        trace = tracer.Trace()
        trace.input = {"question": question, "history": history, "k": k}
        trace.extra = {"chat_model": config.CHAT_MODEL,
                       "collection": config.COLLECTION,
                       "top_k": config.TOP_K}
        if not question:
            return Prepared([], [], [], trace=trace)

        precheck, rewrite = self.analyze(
            question, history, trace, trace.root_id)
        return self.assemble(question, k, history, precheck, rewrite, trace)

    def analyze(self, question: str, history: list[dict],
                trace: tracer.Trace,
                parent_id: str = "") -> tuple[guard.Precheck, Rewrite]:
        """并行执行意图路由和查询改写，失败时各自降级。"""
        with ThreadPoolExecutor(max_workers=2) as pool:
            precheck_future = pool.submit(
                self._route_intent, question, trace, parent_id)
            rewrite_future = pool.submit(
                self._rewrite_query, question, history, trace, parent_id)
            return precheck_future.result(), rewrite_future.result()

    def assemble(self, question: str, k: int, history: list[dict],
                 precheck: guard.Precheck, rewrite: Rewrite,
                 trace: tracer.Trace) -> Prepared:
        """意图通过后，调用知识召回并组装可控生成的 Prompt。"""
        if precheck.category != "normal":
            return Prepared(rewrite.queries, [], [], precheck.category, trace)

        recalled = self.recall.recall(rewrite.queries, k, trace)
        messages = self.generator.build_messages(
            question, history, recalled.context)
        return Prepared(rewrite.queries, recalled.sources, messages,
                        precheck.category, trace)

    def _cache_lookup(self, question: str, trace: tracer.Trace,
                      parent_id: str = "") -> guard.CacheHit | None:
        """查语义缓存；异常按未命中处理。"""
        try:
            with trace.span(
                    "cache", {"question": question}, parent_id=parent_id,
                    kind="cache",
                    extra={"threshold": config.CACHE_THRESHOLD,
                           "entries": [q for q, _ in self.cache.entries]}
            ) as span:
                hit = self.cache.lookup(question)
                span.output = {
                    "hit": bool(hit),
                    "score": round(hit.score, 4) if hit else 0.0,
                    "matched": hit.question if hit else "",
                    "answer": hit.answer if hit else "",
                }
                return hit
        except Exception:
            return None

    def _route_intent(self, question: str, trace: tracer.Trace,
                      parent_id: str = "") -> guard.Precheck:
        """意图路由（前置检查）；异常时按 normal 放行，避免拖垮问答。"""
        try:
            with trace.span(
                    "precheck", {}, parent_id=parent_id, kind="llm",
                    extra={"model": config.CHAT_MODEL,
                           "temperature": config.PRECHECK_TEMPERATURE}
            ) as span:
                result = guard.check(question)
                span.input = {"messages": result.prompt}
                span.output = {"category": result.category,
                               "raw_output": result.raw}
                span.usage = result.usage
                span.extra["request_id"] = result.request_id
                return result
        except Exception:
            return guard.Precheck("normal")

    def _rewrite_query(self, question: str, history: list[dict],
                       trace: tracer.Trace,
                       parent_id: str = "") -> Rewrite:
        """查询改写；异常时退回原问题。"""
        try:
            with trace.span(
                    "rewrite", {"question": question, "history": history},
                    parent_id=parent_id, kind="llm",
                    extra={"model": config.CHAT_MODEL,
                           "temperature": config.REWRITE_TEMPERATURE,
                           "max_queries": config.MAX_QUERIES,
                           "skipped": not history}
            ) as span:
                result = self.rewrite(question, history)
                span.input["messages"] = result.prompt
                span.output = {"queries": result.queries,
                               "raw_output": result.raw}
                span.usage = result.usage
                span.extra["request_id"] = result.request_id
                return result
        except Exception:
            return Rewrite([question])

    def rewrite(self, question: str, history: list[dict]) -> Rewrite:
        """用历史把当前问题改写成 1-3 个独立检索查询。"""
        if not history:
            return Rewrite([question])
        messages = [
            {"role": "system", "content": config.QUERY_REWRITE_SYSTEM},
            {"role": "user", "content":
                f"【对话历史】\n{generation.history_text(history)}\n\n"
                f"【当前问题】\n{question}\n\n"
                f"每行一个查询，最多 {config.MAX_QUERIES} 行，不要编号。"},
        ]
        result = serve_api.chat_result(
            messages, temperature=config.REWRITE_TEMPERATURE)
        return Rewrite(_clean_queries(result.text) or [question],
                       result.request_id, result.usage, result.text, messages)

    def retrieve(self, queries: list[str], k: int,
                 trace: tracer.Trace | None = None):
        """兼容入口：委托知识召回模块执行混合检索。"""
        k = max(1, min(k, config.CANDIDATE_K))
        return self.recall.retrieve(queries, k, trace)

    def generate(self, prepared: Prepared) -> Iterator[dict]:
        """流式生成回答：转发 delta，结束时完成校验并产出 done。"""
        for event in self.generator.stream(
                prepared.messages, len(prepared.sources),
                prepared.trace, prepared.trace.root_id):
            if event["event"] == "delta":
                yield event
                continue
            produced: generation.GenerationResult = event["result"]
            final = produced.reply
            if not produced.streamed:
                yield {"event": "delta", "text": final.answer}
            _finish(prepared, final)
            # 流式文本可能含越界引用；done.answer 是清洗后的最终版本
            yield {"event": "done", "result": _result(prepared, final)}


def _trim_history(history: list[dict] | None) -> list[dict]:
    """保留最近的合法消息，并限制条数与总字符数。"""
    messages = []
    for message in history or []:
        role = str(message.get("role", "")).lower()
        content = str(message.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    candidates = messages[-config.HISTORY_MAX_MESSAGES:]
    kept: list[dict] = []
    total = 0
    for message in reversed(candidates):
        size = len(message["content"])
        if kept and total + size > config.HISTORY_MAX_CHARS:
            break
        kept.append(message)
        total += size
    kept.reverse()

    while kept and kept[0]["role"] == "assistant":
        kept.pop(0)
    if not kept:
        newest_user = next(
            (message for message in reversed(candidates)
             if message["role"] == "user"), None)
        if newest_user:
            kept = [newest_user]
    return kept


_LIST_PREFIX_RE = re.compile(r"^(?:[-*•]|\d+[.、)])\s*")
_QUERY_PREFIX_RE = re.compile(
    r"^[*`\s]*(?:查询|改写|query)\s*\d*\s*[:：][*`\s]*", re.IGNORECASE)


def _clean_queries(text: str) -> list[str]:
    """把改写结果拆成去重后的 query 列表。"""
    out = []
    for line in str(text or "").splitlines():
        line = _LIST_PREFIX_RE.sub("", line.strip())
        query = _QUERY_PREFIX_RE.sub("", line).strip().strip('"“”`')
        if query and query not in out:
            out.append(query)
    return out[:config.MAX_QUERIES]


def _meta(prepared: Prepared, cached: bool) -> dict:
    """构造 meta 事件，带上 trace_id 便于串联。"""
    return {"event": "meta", "query": prepared.query,
            "queries": prepared.queries, "sources": prepared.sources,
            "category": prepared.category, "cached": cached,
            "trace_id": prepared.trace.trace_id}


def _finish(prepared: Prepared, reply: generation.Reply) -> None:
    """记录 respond 节点并冻结 Trace，阻止迟到的并行 Span。"""
    trace = prepared.trace
    trace.add(
        "respond",
        {"reply_type": reply.reply_type, "action": reply.action,
         "cached": reply.cached},
        {"answer_chars": len(reply.answer),
         "citations": reply.citations,
         "invalid_citations": reply.invalid_citations},
        parent_id=trace.root_id, kind="respond")
    trace.freeze({
        "answer": reply.answer,
        "reply_type": reply.reply_type,
        "action": reply.action,
        "category": prepared.category,
        "cached": reply.cached,
        "citations": reply.citations,
        "invalid_citations": reply.invalid_citations,
        "source_count": len(prepared.sources),
    })
    try:
        _trace_store().append(trace.to_dict())
    except Exception:
        pass  # 轨迹落盘失败不影响回答


def _result(prepared: Prepared, reply: generation.Reply) -> dict:
    """组装 done 事件的返回结构。"""
    return {
        "answer": reply.answer,
        "type": reply.reply_type,
        "query": prepared.query,
        "queries": prepared.queries,
        "sources": prepared.sources,
        "citations": reply.citations,
        "invalid_citations": reply.invalid_citations,
        "citation_ok": reply.citation_ok,
        "category": prepared.category,
        "cached": reply.cached,
        "action": reply.action,
        "trace": prepared.trace.to_dict(),
    }


def _reply_events(prepared: Prepared,
                  reply: generation.Reply) -> Iterator[dict]:
    """把不需要生成模型的回复转成 delta / done 事件。"""
    yield {"event": "delta", "text": reply.answer}
    _finish(prepared, reply)
    yield {"event": "done", "result": _result(prepared, reply)}


@lru_cache(maxsize=1)
def _trace_store() -> tracer.TraceStore:
    """复用轨迹落盘器；路径见 config.TRACE_FILE。"""
    return tracer.TraceStore(config.TRACE_FILE)


def main() -> None:
    """命令行入口：build 建索引，ask 问问题。"""
    parser = argparse.ArgumentParser(description="Week7 RAG Agent")
    sub = parser.add_subparsers(dest="cmd")

    build_parser = sub.add_parser("build", help="从 chunks.json 建向量索引")
    build_parser.add_argument("--force", action="store_true")

    ask_parser = sub.add_parser("ask", help="检索并回答")
    ask_parser.add_argument("question")
    ask_parser.add_argument("-k", type=int, default=config.TOP_K)
    ask_parser.add_argument("--history", help="历史 JSON 文件，列表格式")
    ask_parser.add_argument("--no-stream", action="store_true",
                            help="关闭流式输出")
    ask_parser.add_argument("--trace", action="store_true",
                            help="打印完整 Trace")
    args = parser.parse_args()

    if args.cmd == "build":
        build(force=args.force)
    elif args.cmd == "ask":
        history = json.loads(Path(args.history).read_text(encoding="utf-8")) \
            if args.history else None
        agent = RAGAgent()
        if not args.no_stream:
            for event in agent.run(args.question, args.k, history):
                if event["event"] == "delta":
                    print(event["text"], end="", flush=True)
                elif event["event"] == "done":
                    result = event["result"]
                    print(f"\n\n类型：{result['type']} | "
                          f"动作：{result['action']} | "
                          f"类别：{result['category']} | "
                          f"缓存：{result['cached']}")
                    print(f"引用：{result['citations'] or '无'}")
                    if args.trace:
                        print(json.dumps(result["trace"], ensure_ascii=False,
                                         indent=2))
        else:
            result = agent.answer(args.question, args.k, history)
            print(f"[{result['type']}] {result['answer']}")
            print(f"动作：{result['action']} | 类别：{result['category']} | "
                  f"缓存：{result['cached']}")
            print(f"检索 query：{' / '.join(result['queries'])}")
            print(f"引用：{result['citations'] or '无'}")
            if result["invalid_citations"]:
                print(f"越界引用：{result['invalid_citations']}")
            print("\n来源：")
            for source in result["sources"]:
                print(f"[{source['rank']}] {source['doc_type']} | "
                      f"{source['title']}{source['location']} | "
                      f"{source['href']}")
            if args.trace:
                print(json.dumps(result["trace"], ensure_ascii=False,
                                 indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
