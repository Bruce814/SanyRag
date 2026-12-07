"""请求级 Trace：记录节点输入输出、Prompt、原始输出、耗时、状态与 Token 用量。"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import threading
import time
import uuid


def _fmt_ts(ts: float) -> str:
    """把时间戳格式化成带时区的本地时间。"""
    return datetime.fromtimestamp(ts).astimezone().isoformat(
        timespec="milliseconds")


@dataclass
class Span:
    """一个节点的执行记录。"""

    name: str
    input: dict = field(default_factory=dict)
    output: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    parent_id: str = ""
    kind: str = "node"
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    started_ts: float = field(default_factory=time.time)
    started: float = field(default_factory=time.perf_counter)
    duration_ms: float = 0.0
    status: str = "ok"
    error: str = ""

    def finish(self, status: str = "ok", error: str = "") -> None:
        """结束计时并写入状态。"""
        self.duration_ms = round(
            (time.perf_counter() - self.started) * 1000, 2)
        self.status, self.error = status, error

    def to_dict(self) -> dict:
        """转成可序列化的字典。"""
        return {
            "name": self.name,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "kind": self.kind,
            "started_at": _fmt_ts(self.started_ts),
            "ended_at": _fmt_ts(self.started_ts + self.duration_ms / 1000),
            "duration_ms": self.duration_ms,
            "status": self.status,
            "error": self.error,
            "input": self.input,
            "output": self.output,
            "usage": self.usage,
            "extra": self.extra,
        }


class Trace:
    """一次请求的 Trace：根节点、Span 列表和汇总信息。"""

    def __init__(self, trace_id: str | None = None) -> None:
        """初始化 Trace ID、根节点、输入输出和线程锁。"""
        self.trace_id = trace_id or uuid.uuid4().hex
        self.root_id = uuid.uuid4().hex[:8]
        self.input: dict = {}
        self.output: dict = {}
        self.extra: dict = {}
        self._spans: list[Span] = []
        self._lock = threading.Lock()
        self._started_ts = time.time()
        self._started = time.perf_counter()
        self._finished_ts: float | None = None
        self._finished: float | None = None
        self._frozen = False

    @contextmanager
    def span(self, name: str, input: dict | None = None, *, parent_id: str = "",
             kind: str = "node", extra: dict | None = None):
        """记录一个节点的耗时、状态、输入输出和专属信息。"""
        span = Span(name, input or {}, parent_id=parent_id, kind=kind,
                    extra=extra or {})
        try:
            yield span
        except Exception as exc:
            span.finish("error", f"{type(exc).__name__}: {exc}")
            self._add(span)
            raise
        else:
            span.finish()
            self._add(span)

    def add(self, name: str, input: dict, output: dict, *,
            usage: dict | None = None, extra: dict | None = None,
            parent_id: str = "", kind: str = "node") -> None:
        """追加一个已完成的节点。"""
        span = Span(name, input, output, usage or {}, extra or {},
                    parent_id, kind)
        span.finish()
        self._add(span)

    def freeze(self, output: dict | None = None) -> None:
        """冻结 Trace，忽略迟到的并行任务，并记录根节点输出。"""
        with self._lock:
            if self._finished is None:
                self._finished_ts = time.time()
                self._finished = time.perf_counter()
            if output is not None:
                self.output = output
            self._frozen = True

    def to_dict(self) -> dict:
        """输出根节点、汇总信息和按开始时间排序的 Span 列表。"""
        with self._lock:
            spans = sorted(self._spans, key=lambda span: span.started_ts)
            finished = self._finished or time.perf_counter()
            finished_ts = self._finished_ts or time.time()

        total_ms = round((finished - self._started) * 1000, 2)
        names = {self.root_id: "request",
                 **{span.span_id: span.name for span in spans}}
        span_dicts = []
        for span in spans:
            item = span.to_dict()
            item["parent"] = names.get(span.parent_id, "")
            span_dicts.append(item)

        errors = [{"span": span.name, "kind": span.kind,
                   "error": span.error}
                  for span in spans if span.status == "error"]
        status = "error" if errors else "ok"
        by_kind: dict[str, float] = {}
        for span in spans:
            by_kind[span.kind] = round(
                by_kind.get(span.kind, 0.0) + span.duration_ms, 2)
        llm_spans = [span for span in spans if span.kind == "llm"]
        retrieval_spans = [span for span in spans if span.kind == "retrieval"]

        root = Span("request", self.input, self.output, {}, self.extra,
                    "", "request", self.root_id,
                    self._started_ts, self._started)
        root.duration_ms = total_ms
        root.status = status
        root.error = errors[0]["error"] if errors else ""
        root_dict = root.to_dict()
        root_dict["parent"] = ""
        root_dict["ended_at"] = _fmt_ts(finished_ts)

        return {
            "trace_id": self.trace_id,
            "started_at": _fmt_ts(self._started_ts),
            "finished_at": _fmt_ts(finished_ts),
            "duration_ms": total_ms,
            "status": status,
            "input": self.input,
            "output": self.output,
            "summary": {
                "span_count": len(span_dicts) + 1,
                "llm_calls": sum(
                    1 for span in spans
                    if span.kind == "llm"
                    and span.usage.get("total_tokens")),
                "usage": _sum_usage(spans),
                "usage_by_node": _usage_by_node(spans),
                "llm": _llm_nodes(spans),
                "duration_ms": {
                    "total": total_ms,
                    "llm": _wall_ms(llm_spans),
                    "retrieval": _wall_ms(retrieval_spans),
                    "by_kind_sum": by_kind,
                },
                "parallel": _parallel_metrics(spans),
                "path": ["request"] + [span.name for span in spans],
                "errors": errors,
            },
            "spans": [root_dict] + span_dicts,
        }

    def save(self, path: str | Path) -> None:
        """把当前 Trace 追加到 JSONL 文件，便于测试报告与前端回看。"""
        TraceStore(path).append(self.to_dict())

    def _add(self, span: Span) -> None:
        """线程安全地追加 Span；冻结后忽略。"""
        with self._lock:
            if not self._frozen:
                self._spans.append(span)


def _sum_usage(spans: list[Span]) -> dict:
    """汇总所有节点上报的 Token 用量。"""
    total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for span in spans:
        for key in total:
            value = span.usage.get(key)
            if isinstance(value, (int, float)):
                total[key] += int(value)
    return total if total["total_tokens"] else {}


def _wall_ms(spans: list[Span]) -> float:
    """计算一组 Span 从最早开始到最晚结束的墙钟耗时。"""
    if not spans:
        return 0.0
    start = min(span.started_ts for span in spans)
    end = max(span.started_ts + span.duration_ms / 1000 for span in spans)
    return round((end - start) * 1000, 2)


def _usage_by_node(spans: list[Span]) -> dict[str, dict]:
    """按节点汇总 Token；同名节点会累加。"""
    result: dict[str, dict] = {}
    for span in spans:
        if not span.usage:
            continue
        node = result.setdefault(span.name, {})
        for key, value in span.usage.items():
            if isinstance(value, (int, float)):
                node[key] = node.get(key, 0) + int(value)
    return result


def _llm_nodes(spans: list[Span]) -> list[dict]:
    """汇总每次 LLM 调用的模型、request_id、耗时、首 token 与 Token。"""
    return [{
        "name": span.name,
        "model": str(span.extra.get("model") or ""),
        "request_id": str(span.extra.get("request_id") or ""),
        "duration_ms": span.duration_ms,
        "first_token_ms": span.extra.get("first_token_ms", 0.0),
        "streamed": bool(span.extra.get("streamed", False)),
        "status": span.status,
        "usage": span.usage,
    } for span in spans if span.kind == "llm"]


def _parallel_metrics(spans: list[Span]) -> list[dict]:
    """计算并行节点的墙钟耗时、子任务总耗时与并行节省时间。"""
    result: list[dict] = []
    for span in spans:
        if span.kind != "parallel":
            continue
        children = [child for child in spans
                    if child.parent_id == span.span_id]
        work = round(sum(child.duration_ms for child in children), 2)
        result.append({
            "name": span.name,
            "wall_ms": span.duration_ms,
            "child_work_ms": work,
            "saved_ms": round(max(0.0, work - span.duration_ms), 2),
            "lanes": [{"name": child.name,
                       "duration_ms": child.duration_ms,
                       "status": child.status}
                      for child in children],
        })
    return result


class TraceStore:
    """把每次请求的 Trace 追加到 JSONL 文件。"""

    def __init__(self, path: str | Path) -> None:
        """记录文件路径与写入锁。"""
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, trace: dict) -> None:
        """追加一条完整轨迹；写入失败由调用方决定是否忽略。"""
        record = {"saved_at": _fmt_ts(time.time()), **trace}
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(line)

    def load(self, trace_id: str = "", limit: int = 0) -> list[dict]:
        """读取轨迹；trace_id 为空返回全部，limit>0 时只取最近 N 条。"""
        if not self.path.exists():
            return []
        with self._lock:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        records = []
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if trace_id and record.get("trace_id") != trace_id:
                continue
            records.append(record)
        return records[-limit:] if limit > 0 else records


def main() -> None:
    """命令行查看落盘轨迹：list 看摘要，show 看完整 JSON。"""
    parser = argparse.ArgumentParser(description="查看 Agent 执行轨迹")
    parser.add_argument("--file", default="traces/agent_trace.jsonl")
    sub = parser.add_subparsers(dest="cmd")

    list_parser = sub.add_parser("list", help="列出最近的轨迹摘要")
    list_parser.add_argument("-n", type=int, default=10)

    show_parser = sub.add_parser("show", help="打印一条完整轨迹")
    show_parser.add_argument("trace_id")

    args = parser.parse_args()
    store = TraceStore(args.file)

    if args.cmd == "show":
        records = store.load(args.trace_id, limit=1)
        if not records:
            print("没有找到该 trace_id")
            return
        print(json.dumps(records[0], ensure_ascii=False, indent=2))
        return

    for record in store.load(limit=args.n):
        summary = record.get("summary") or {}
        output = record.get("output") or {}
        print(f"{str(record.get('trace_id', ''))[:8]}  "
              f"{record.get('duration_ms', 0):>8.1f}ms  "
              f"{str(record.get('status', '')):<5}  "
              f"category={str(output.get('category', '')):<9} "
              f"cached={output.get('cached', False)}  "
              f"spans={summary.get('span_count', 0)}")


if __name__ == "__main__":
    main()
