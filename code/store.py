"""本地 JSON 会话存储：读取、追加和清空 Session.json。"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from threading import Lock

import config


class ChatStore:
    """把最近若干条对话保存到 Session.json。"""

    def __init__(self, path: Path = config.SESSION) -> None:
        """记录存储路径和写入锁。"""
        self.path = path
        self._lock = Lock()

    def load(self) -> list[dict]:
        """读取消息列表；文件缺失或损坏时返回空列表。"""
        with self._lock:
            return self._read()

    def append_turn(self, question: str, result: dict) -> None:
        """追加一轮问答，只保留最近的消息。"""
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        with self._lock:
            trace_id = str(result.get("trace_id") or
                           (result.get("trace") or {}).get("trace_id") or "")
            messages = self._read() + [
                {"role": "user", "content": question, "created_at": now},
                {"role": "assistant", "content": result.get("answer", ""),
                 "type": result.get("type", "reply"),
                 "sources": result.get("sources", []),
                 "trace_id": trace_id,
                 "created_at": now},
            ]
            self._write(messages[-config.SESSION_MAX_MESSAGES:])

    def clear(self) -> None:
        """清空本地对话。"""
        with self._lock:
            self._write([])

    def _read(self) -> list[dict]:
        """读取 JSON 里的消息数组。"""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        messages = data.get("messages") if isinstance(data, dict) else data
        return messages if isinstance(messages, list) else []

    def _write(self, messages: list[dict]) -> None:
        """原子写回消息数组。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps({"messages": messages},
                                   ensure_ascii=False, indent=2),
                        encoding="utf-8")
        temp.replace(self.path)
