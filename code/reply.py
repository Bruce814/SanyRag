"""解析「回复类型 / 回复内容」协议，支持逐段流式输入。"""

from __future__ import annotations

import re


_REPLY_TYPE_RE = re.compile(
    r"[*`]*回复类型[*`]*\s*[:：]\s*[\s*`\"'“”]*(reply|UNSUPPORT)",
    re.IGNORECASE)
_REPLY_CONTENT_RE = re.compile(r"[*`]*回复内容[*`]*\s*[:：][ \t*`]*")
# 模型有时省略协议头，只输出第一行 UNSUPPORT / reply
_BARE_TYPE_RE = re.compile(
    r"^[*`\s]*(reply|UNSUPPORT)[*`\s]*\r?\n", re.IGNORECASE)


def _strip_leading_fence(text: str) -> str:
    """去掉开头的 Markdown 代码围栏行。"""
    text = text.lstrip()
    while text.startswith("```"):
        _, separator, rest = text.partition("\n")
        if not separator:
            return text
        text = rest.lstrip()
    return text


def _strip_fence(text: str) -> str:
    """去掉正文外层的 Markdown 代码围栏。"""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[^\n]*\n?", "", text, count=1)
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def _normalize_type(value: str) -> str:
    """把模型输出的类型规范成 reply / UNSUPPORT。"""
    return "UNSUPPORT" if value.strip().upper() == "UNSUPPORT" else "reply"


class ReplyParser:
    """解析「回复类型 / 回复内容」协议，支持逐段流式输入。"""

    def __init__(self) -> None:
        """初始化回复类型、正文缓冲和解析状态。"""
        self.reply_type = ""
        self.content = ""
        self._buffer = ""
        self._started = False
        self._tail = ""

    def feed(self, delta: str) -> str:
        """喂入一段流式文本，返回可以立即展示的正文。"""
        if self._started:
            self.content += delta
            return self._emit(delta)

        self._buffer = _strip_leading_fence(self._buffer + delta)
        if not self.reply_type:
            bare = _BARE_TYPE_RE.match(self._buffer)
            if bare:
                self.reply_type = _normalize_type(bare.group(1))
                self._buffer = self._buffer[bare.end():]
        type_match = _REPLY_TYPE_RE.search(self._buffer)
        if type_match:
            self.reply_type = _normalize_type(type_match.group(1))

        content_match = _REPLY_CONTENT_RE.search(self._buffer)
        if content_match and self._content_ready(content_match):
            self._started = True
            content = self._buffer[content_match.end():]
            self._buffer = ""
            self.content += content
            return self._emit(content)

        # 只有第一行明确不是协议时才兜底，避免把流式中的协议头当正文
        if self._fallback():
            self._started = True
            content = self._buffer.lstrip()
            self._buffer = ""
            self.content += content
            return self._emit(content)
        return ""

    def finish(self) -> tuple[str, str]:
        """结束解析，返回规范化的回复类型与正文。"""
        if not self._started:
            text = _strip_fence(self._buffer)
            type_match = _REPLY_TYPE_RE.search(text)
            content_match = _REPLY_CONTENT_RE.search(text)
            if type_match and not self.reply_type:
                self.reply_type = _normalize_type(type_match.group(1))
            if content_match:
                text = text[content_match.end():]
            elif type_match:
                text = text[type_match.end():].lstrip(" :：\n*`")
            self.content = text
        self.content = _strip_fence(self.content)
        kind = self.reply_type or (
            "reply" if self.content.strip() else "UNSUPPORT")
        return kind, self.content.strip()

    def _content_ready(self, match: re.Match) -> bool:
        """确认内容标记后的 Markdown 修饰已经结束。"""
        tail = self._buffer[match.end():]
        return bool(tail.strip("*` \t")) or "\n" in tail

    def _emit(self, text: str) -> str:
        """暂存可能构成结尾代码围栏的反引号，避免流式输出脏字符。"""
        self._tail += text
        match = re.search(r"`{1,3}\s*$", self._tail)
        if not match:
            out, self._tail = self._tail, ""
            return out
        out = self._tail[:match.start()]
        self._tail = self._tail[match.start():]
        return out

    def _fallback(self) -> bool:
        """判断第一行是否已明确不是回复协议。"""
        text = self._buffer
        if not text or text.startswith("```"):
            return False
        first, separator, _ = text.partition("\n")
        first = first.strip().lstrip("*` \t")
        if not first or first.startswith(("回复类型", "回复内容")):
            return False
        return bool(separator)
