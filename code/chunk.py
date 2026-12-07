"""把 ParsedDoc 切成检索用的 Chunk。

Loader 保留原始块；Chunker 按文档类型聚合，并补齐图片的 OCR / Caption。

输入/输出
输入： parsed_docs.json 【Loader的返回结果】
输出： chunks.json 【将丢入给 向量数据库的 文件格式】

"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from io import BytesIO
from pathlib import Path
import argparse
import json
import re
import shutil
import subprocess

import imageio_ffmpeg
from langchain_core.documents import Document

try:
    from PIL import Image
except ImportError:                            # 可选：仅用于特殊图片转码和尺寸过滤
    Image = None

import config
import serve_api

class ImageCache:
    """按资产路径缓存图片的模型输出。"""

    def __init__(self, path: Path) -> None:
        """读取已有缓存；文件不存在时从空表开始。"""
        self.path = Path(path)
        self.data: dict[str, str] = (
            json.loads(self.path.read_text(encoding="utf-8"))
            if self.path.exists() else {})

    def get(self, asset_path: str | None) -> str:
        """返回一张图片的缓存文本。"""
        return self.data.get(asset_path or "", "")

    def put(self, asset_path: str | None, text: str) -> None:
        """写入一张图片的缓存并立即落盘。"""
        if asset_path and text and self.data.get(asset_path) != text:
            self.data[asset_path] = text
            self.save()

    def prune(self, doc_id: str, keep: set[str]) -> None:
        """删除某篇文档下已失效的缓存。"""
        stale = [key for key in self.data
                 if key.startswith(f"{doc_id}_") and key not in keep]
        if stale:
            for key in stale:
                del self.data[key]
            self.save()

    def save(self) -> None:
        """把缓存写回 JSON。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8")


## 不好理解 Chunk，就把它和 Block 等效。 

@dataclass
class Chunk:
    """一个可检索块。"""

    chunk_id: str
    doc_id: str
    doc_type: str
    chunk_index: int ## 0,1,2,3
    title: str
    text: str
    embed_text: str ## 需要学习怎么拼接，⭐️⭐️
    heading_path: list[str] = field(default_factory=list)
    page: int | None = None
    time: tuple[float, float] | None = None
    asset_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """转成 JSON 友好的字典。"""
        data = asdict(self)
        if self.time is not None:
            data["time"] = list(self.time)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        """从 chunks.json 还原。"""
        data = dict(data)
        if data.get("time"):
            data["time"] = tuple(data["time"])
        return cls(**data)

    def to_document(self) -> Document:
        """转成 LangChain Document。"""
        meta = {"chunk_id": self.chunk_id, "doc_id": self.doc_id,
                "doc_type": self.doc_type, "title": self.title,
                "heading": " > ".join(self.heading_path), "text": self.text,
                "assets": ",".join(self.asset_paths)}
        if self.page is not None:
            meta["page"] = self.page
        if self.time is not None:
            meta["start"], meta["end"] = self.time
        return Document(page_content=self.embed_text, metadata=meta)


# ---------------------------------------------------------------- 图片文本

RASTER = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


def image_bytes(path: Path) -> bytes | None:
    """读取图片；过小的图标返回 None，JPEG 2000 等格式转成 PNG。"""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if Image is None:
        return data
    try:
        with Image.open(BytesIO(data)) as image:
            if min(image.size) < config.CAPTION_MIN_PX:
                return None
            if path.suffix.lower() in RASTER:
                return data
            output = BytesIO()
            image.convert("RGB").save(output, format="PNG")
            return output.getvalue()
    except Exception:
        if path.suffix.lower() in RASTER:
            return data
        return None


class ImageText:
    """图片文本：源图注 → OCR 缓存 → 生成式 Caption。"""

    def __init__(self, caption_max: int) -> None:
        """加载两个缓存并设置本篇的 Caption 预算。"""
        self.ocr = ImageCache(config.PIC2OCR)
        self.caption = ImageCache(config.PIC2CAPTION)
        self.caption_max = caption_max
        self.caption_calls = 0

    def get(self, block: dict) -> str:
        """返回图片块可用的文本，没有信息时返回空串。"""
        text = self.source(block)
        if text:
            return text
        asset = block.get("asset_path")
        text = self.ocr.get(asset) 
        # if text:
        #     return text
        return self.generate(asset)

    @staticmethod
    def source(block: dict) -> str:
        """取源文件自带的图注，过滤“图片1”这类占位符。"""
        text = str(block.get("caption") or block.get("content") or "").strip()
        if not text:
            return ""
        if GENERIC_ALT.fullmatch(text):
            return ""
        return text

    def generate(self, asset: str | None) -> str:
        """命中缓存则直接返回，否则调用低成本 VLM 并写缓存。"""
        cached = self.caption.get(asset)
        if cached:
            return cached
        if not asset or self.caption_calls >= self.caption_max:
            return ""
        data = image_bytes(config.CORPUS / asset)
        if data is None:
            return ""
        self.caption_calls += 1
        try:
            text = serve_api.caption_image(data)
        except Exception as error:
            print(f"  ! {asset} Caption 失败：{type(error).__name__}: {error}")
            return ""
        self.caption.put(asset, text)
        return text


# ---------------------------------------------------------------- 公共层

def linearize_table(rows: list[list[str]]) -> str:
    """把表格行转成“列名: 值”的检索文本，兼容跨列标题和合并表头。"""
    ## 数据清洗
    clean_rows = []
    for row in rows or []:
        if not row:
            continue
        cells = []
        for cell in row:
            cells.append(" ".join(str(cell).split()))
        clean_rows.append(cells)
    if not clean_rows:
        return ""

    # 找表头。 表头是第一条有两个以上非空单元格的行；之前的行视为跨列标题
    header_index = 0
    for index, row in enumerate(clean_rows):
        filled = 0
        for cell in row:
            if cell:
                filled += 1
        if filled >= 2:
            header_index = index
            break

    title_parts = []
    for row in clean_rows[:header_index]:
        for cell in row:
            if cell:
                title_parts.append(cell)
    head = clean_rows[header_index]
    lines = []
    if title_parts:
        lines.append(" ".join(title_parts))

    ## 核心逻辑。
    for row in clean_rows[header_index + 1:]:
        parts = []
        for index, value in enumerate(row):
            if not value:
                continue
            key = ""
            if index < len(head):
                key = head[index]
            if key:
                parts.append(f"{key}: {value}")
            else:
                parts.append(value)
        if parts:
            lines.append("；".join(parts))
    return "\n".join(lines)


def split_long(text: str, limit: int) -> list[str]:
    """按句子边界切开超长段落；单句仍超长时硬切。"""
    out, buf = [], ""
    # 在句号、问号、感叹号、分号后断开，如 "第一句。第二句" → ["第一句。", "第二句"]
    for sentence in re.split(r"(?<=[。！？!?；;])", text):
    # for sentence in re.split(r"(?<=[\n])", text):
        if len(sentence) > limit:
            if buf:
                out.append(buf)
                buf = ""
            start = 0
            while start < len(sentence):
                out.append(sentence[start:start + limit])
                start += limit
        elif buf and len(buf) + len(sentence) > limit:
            out.append(buf)
            buf = sentence
        else:
            buf += sentence
    if buf:
        out.append(buf)
    return out


def split_paragraph(text: str, limit: int) -> list[str]:
    """把一段文本按段落和句子切到 limit 以内。"""
    out = []
    # 连续两个换行视为段落分隔，如 "第一段\n\n第二段"
    for paragraph in re.split(r"\n{2,}", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) > limit: ## 如果高于1000字
            out.extend(split_long(paragraph, limit))
        else: ### 如果低于1000字
            out.append(paragraph)
    return out



### --------- 类的实现 -----
class BaseChunker:
    """Chunker 公共骨架：文本拼装、长度窗口、过滤和编号。"""

    doc_type = ""
    caption_max = config.CAPTION_MAX

    def __init__(self) -> None:
        """初始化图片文本处理器。"""
        self.images = ImageText(self.caption_max)

    ## 和 Loader 的 load()
    def chunk(self, doc: dict) -> list[Chunk]:
        """切块、过滤并补齐 chunk_index；视频保留时间型 chunk_id。"""
        chunks = []
        for chunk in self.split(doc):
            if self.keep(chunk):
                chunks.append(chunk)
        for index, chunk in enumerate(chunks):
            chunk.chunk_index = index
            if not chunk.chunk_id:
                chunk.chunk_id = f"{doc['doc_id']}-{index:04d}"
        return chunks

    ## 最核心函数（方法），等效于 Loader 的 parse()
    def split(self, doc: dict) -> list[Chunk]:
        """子类实现：把一篇文档切成 Chunk 列表。"""
        raise NotImplementedError

    def keep(self, chunk: Chunk) -> bool:
        """过滤空块和没有字母数字的块。"""
        text = chunk.text.strip()
        return len(text) >= config.MIN_TEXT and any(ch.isalnum() for ch in text)

    def prune(self, doc_id: str, chunks: list[Chunk]) -> None:
        """默认没有可清理的缓存。"""

    def emit(self, doc: dict, text: str, heading=(),
             assets=(), page: int | None = None,
             time: tuple[float, float] | None = None) -> list[Chunk]:
        """按 embed_text 上限切分文本，保证不截断、不丢语义。"""
        path = list(heading)
        prefix = self.embed_text(doc["title"], path, "")
        limit = config.MAX_CHARS - len(prefix)
        if limit < config.MIN_TEXT:
            limit = config.MIN_TEXT
        chunks = []
        for piece in self.pack([text], limit):
            chunks.append(self.make(doc, piece, heading, assets, page, time))
        return chunks

    def make(self, doc: dict, text: str, heading=(),
             assets=(), page: int | None = None,
             time: tuple[float, float] | None = None) -> Chunk:
        """构造 Chunk，chunk_id 由 chunk() 统一补。"""
        path = list(heading)
        asset_paths = []
        for asset in assets:
            if asset and asset not in asset_paths:
                asset_paths.append(asset)
        return Chunk(
            chunk_id="", doc_id=doc["doc_id"], doc_type=doc["doc_type"],
            chunk_index=0, title=doc["title"], text=text,
            embed_text=self.embed_text(doc["title"], path, text),
            heading_path=path, page=page, time=time,
            asset_paths=asset_paths)

    @staticmethod
    def embed_text(title: str, path: list[str] | tuple[str, ...],
                   text: str, limit: int = config.EMBED_MAX) -> str:
        """把标题和章节拼进嵌入文本；超过 limit 时硬截断。"""
        head = " > ".join(path) ## '序号 > 主要参数 > 单位'
        embed = f"{title}｜{head}\n{text}" if head else f"{title}\n{text}"
        if len(embed) <= limit:
            return embed
        return embed[:limit - 1] + "…"

    def block_text(self, block: dict) -> str:
        """取一个块的可读文本；图片走图注 / OCR / Caption。"""
        kind = block.get("type")
        if kind == "image":
            caption = self.images.get(block)
            if not caption:
                return ""
            text = f"[图片] {caption}"
        elif kind == "table":
            text = linearize_table(block.get("content") or [])
        else:
            text = str(block.get("content") or "").strip()
        if is_noise(text):
            return ""
        return text

    @staticmethod
    def assets(blocks: list[dict]) -> list[str]:
        """收集块里的附件路径。"""
        out = []
        for block in blocks:
            asset = block.get("asset_path")
            if asset and asset not in out:
                out.append(asset)
        return out

    @staticmethod
    def pack(texts: list[str], limit: int) -> list[str]:
        """把段落贪心装进不超过 limit 的窗口。"""
        pieces = []
        for text in texts:
            pieces.extend(split_paragraph(text, limit))

        out = []
        buf = ""
        for piece in pieces:
            if not buf:
                buf = piece
            elif len(buf) + len(piece) + 2 <= limit:
                buf = f"{buf}\n\n{piece}"
            else:
                out.append(buf)
                buf = piece
        if buf:
            out.append(buf)

        # 尾块太短时并回上一块，避免产生几百字的碎块
        if len(out) > 1 and len(out[-1]) < config.MIN_CHARS:
            merged = f"{out[-2]}\n\n{out[-1]}"
            if len(merged) <= limit:
                out.pop()
                out[-1] = merged
        return out


# ---------------------------------------------------------------- Markdown

class MarkdownChunker(BaseChunker):
    """Markdown：按三级标题分节，节内按长度窗口切分。"""

    doc_type = "markdown"

    def split(self, doc: dict) -> list[Chunk]:
        """逐节聚合块文本并切分。"""
        chunks = []
        for heading, blocks in self.sections(doc["blocks"]):
            """
            1. 读取 H3 下所有的文本 和 图片；
            2.  图片做caption。
            3. emit：对 H3 下拼接的超长文本 做进一步的切分（按照 [。！]符号进行切分。。
            """
            texts = []
            for block in blocks:
                text = self.block_text(block)
                if text:
                    texts.append(text)
            if not texts:
                continue
            assets = self.assets(blocks)
            chunks.extend(self.emit(doc, "\n\n".join(texts), heading, assets))
        return chunks

    @staticmethod
    def sections(blocks: list[dict]) -> list[tuple[tuple[str, ...], list[dict]]]:
        """按 heading_path 的前三级把连续块分组成章节。"""
        out = []
        key = None
        current = []
        for block in blocks:
            path = tuple((block.get("heading_path") or [])[:3])
            if current and path != key:
                out.append((key or (), current))
                current = []
            key = path
            current.append(block)
        if current:
            out.append((key or (), current))
        return out


# ---------------------------------------------------------------- PDF

class PdfChunker(BaseChunker):
    """PDF：每页一个 chunk。"""

    doc_type = "pdf"

    def split(self, doc: dict) -> list[Chunk]:
        """按页聚合块文本，一页对应一个 chunk。"""
        pages: dict[int, list[dict]] = {}

        ## 下面这部分代码，相当于 Section
        for block in doc["blocks"]:
            page = block.get("page")
            if page is None:
                continue
            if page not in pages:
                pages[page] = []
            pages[page].append(block)

        chunks = []
        for page in sorted(pages):
            blocks = pages[page]
            blocks.sort(key=lambda block: block.get("order", 0))
            texts = []
            for block in blocks:
                text = self.block_text(block)
                if text:
                    texts.append(text)
            if not texts:
                continue
            chunks.extend(self.emit(doc, "\n\n".join(texts),
                                    self.heading(blocks),
                                    self.assets(blocks), page=page))
        return chunks

    @staticmethod
    def heading(blocks: list[dict]) -> list[str]:
        """优先取本页第一个标题块的路径。"""
        for block in blocks:
            if block.get("is_heading") and block.get("heading_path"):
                return block["heading_path"]
        for block in blocks:
            if block.get("heading_path"):
                return block["heading_path"]
        return []


# ---------------------------------------------------------------- 视频

@dataclass
class Frame:
    """窗口内的一帧画面及其 OCR。"""

    time: float
    asset_path: str
    ocr: str = ""


def make_windows(scenes: list[tuple[float, float]],
                 duration: float) -> list[tuple[float, float]]:
    """按场景边界生成 3~30 秒窗口：短合并、长切分。"""
    if duration <= 0:
        return []
    cuts = sorted({0.0, duration, *(start for start, _ in scenes)})
    windows, start = [], 0.0
    for cut in cuts[1:]:
        while cut - start > config.MAX_SEC:
            windows.append((start, start + config.MAX_SEC))
            start += config.MAX_SEC
        if cut - start >= config.MIN_SEC:
            windows.append((start, cut))
            start = cut

    # 末尾不足 3 秒：并回上一窗；合并后超长则均分
    if start < duration:
        if duration - start >= config.MIN_SEC or not windows:
            windows.append((start, duration))
        else:
            first = windows[-1][0]
            if duration - first <= config.MAX_SEC:
                windows[-1] = (first, duration)
            else:
                middle = (first + duration) / 2
                windows[-1:] = [(first, middle), (middle, duration)]
    return windows


def chunk_id(doc_id: str, start: float, end: float) -> str:
    """用 doc_id + 起止毫秒生成稳定 ID，保证同一时间窗复用 Caption 缓存。"""
    return f"{doc_id}_{round(start * 1000):09d}_{round(end * 1000):09d}"


def mmss(seconds: float) -> str:
    """秒数转成 mm:ss。"""
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def mid(block: dict) -> float:
    """返回带时间块的中间时刻。"""
    start, end = block["time"]
    return (start + end) / 2


def clean_ocr(text: str) -> str:
    """过滤 OCR 对无文字画面的占位输出。"""
    text = text.strip()
    return "" if text in {"0", "-1"} else text


def asr_caption(transcripts: list[dict], start: float, end: float) -> str:
    """取窗口内 ASR 的完整句子，并向前后各扩一句；无重叠时前后各补 20 字。"""
    if not transcripts:
        return ""
    hits = [index for index, block in enumerate(transcripts)
            if block["time"][1] > start and block["time"][0] < end]
    if not hits:
        # 兜底：取时间最近的一句，前后各保留 20 字
        full = " ".join(str(block["content"]) for block in transcripts)
        nearest = min(range(len(transcripts)),
                      key=lambda index: abs(mid(transcripts[index])
                                            - (start + end) / 2))
        offset = sum(len(str(block["content"])) + 1
                     for block in transcripts[:nearest])
        text = str(transcripts[nearest]["content"])
        return full[max(0, offset - 20):offset + len(text) + 20]

    first = max(hits[0] - 1, 0)
    last = min(hits[-1] + 1, len(transcripts) - 1)
    return " ".join(str(transcripts[index]["content"])
                    for index in range(first, last + 1))


def shrink_caption(caption: str, budget: int) -> str:
    """保留 Caption 头尾，中间用省略号代替。"""
    if len(caption) <= budget:
        return caption
    if budget <= 3:
        return caption[:budget]
    head_len = budget * 2 // 3
    tail_len = budget - head_len - 1
    return caption[:head_len] + "…" + caption[-tail_len:]


class VideoChunker(BaseChunker):
    """视频：3~30 秒窗口，3 帧 OCR + ASR 上下文生成画面 Caption。"""

    doc_type = "video"

    def __init__(self) -> None:
        """初始化图片文本处理器和视频 Caption 缓存。"""
        super().__init__()
        self.captions = ImageCache(config.CHUNK2CAPTION)

    def keep(self, chunk: Chunk) -> bool:
        """视频块只过滤空文本，保留短字幕。"""
        text = chunk.text.strip()
        return bool(text) and any(char.isalnum() for char in text)

    def split(self, doc: dict) -> list[Chunk]:
        """按时间窗切分，并为每个窗口生成 Caption。"""
        video = config.ROOT / doc["source_path"]
        duration = float(doc["metadata"]["duration_sec"])
        edges = [tuple(scene) for scene in doc["metadata"].get("scenes", [])]
        transcripts = [block for block in doc["blocks"]
                       if block.get("type") == "transcript" and block.get("time")]

        chunks = []
        for start, end in make_windows(edges, duration):
            start, end = round(start, 2), round(end, 2)
            frames = self.frames(doc["doc_id"], video, start, end)
            asr = asr_caption(transcripts, start, end)
            ocr = "\n".join(dict.fromkeys(
                frame.ocr for frame in frames if frame.ocr))
            cid = chunk_id(doc["doc_id"], start, end)
            caption = self.caption(cid, frames, asr)
            transcript = " ".join(str(block["content"])
                                  for block in transcripts
                                  if start <= mid(block) < end)
            if not (transcript or ocr or caption):
                continue
            text = self.scene_text(transcript, ocr, caption)
            chunks.append(self.make(cid, doc, start, end, frames, text))
        return chunks

    def frames(self, doc_id: str, video: Path, start: float,
               end: float) -> list[Frame]:
        """在窗口的 10% / 50% / 90% 处抽 3 帧，并逐帧 OCR。"""
        frames = []
        for ratio in config.FRAME_RATIOS:
            moment = start + (end - start) * ratio
            asset = f"assets/{doc_id}_t{int(moment * 1000):09d}.jpg"
            data = extract_frame(video, moment, config.CORPUS / asset)
            if data is None:
                continue
            try:
                ocr = clean_ocr(serve_api.ocr_image(data))
            except Exception as error:
                print(f"  ! OCR 失败 {asset}：{type(error).__name__}: {error}")
                ocr = ""
            frames.append(Frame(round(moment, 2), asset, ocr))
        return frames

    def caption(self, cid: str, frames: list[Frame], asr: str) -> str:
        """按 chunk_id 缓存 Caption；命中时不再调用 VLM。"""
        cached = self.captions.get(cid)
        if cached:
            return cached
        if not frames:
            return ""
        images = [(config.CORPUS / frame.asset_path).read_bytes()
                  for frame in frames]
        try:
            text = serve_api.caption_frames(
                images, [frame.ocr for frame in frames], asr)
        except Exception as error:
            print(f"  ! Caption 失败 {cid}：{type(error).__name__}: {error}")
            return ""
        self.captions.put(cid, text)
        return text

    def prune(self, doc_id: str, chunks: list[Chunk]) -> None:
        """删除该视频已失效的 Caption 缓存。"""
        self.captions.prune(doc_id, {chunk.chunk_id for chunk in chunks})

    @staticmethod
    def scene_text(transcript: str, ocr: str, caption: str) -> str:
        """拼出 chunk 的检索文本：语音 + 画面文字 + 画面描述。"""
        parts = []
        if transcript:
            parts.append(f"[语音] {transcript}")
        if ocr:
            parts.append(f"[画面文字] {ocr}")
        if caption:
            parts.append(f"[画面] {caption}")
        return "\n".join(parts)

    @staticmethod
    def video_embed_text(title: str, start: float, end: float, text: str,
                         limit: int = config.EMBED_MAX) -> str:
        """拼视频嵌入文本；超过 limit 时保留 Caption 头尾。"""
        head = f"{title}｜{mmss(start)}-{mmss(end)}\n"
        embed = head + text
        if len(embed) <= limit:
            return embed
        marker = "[画面] "
        body, found, caption = text.partition(marker)
        budget = limit - len(head) - len(body) - len(marker)
        if not found or budget <= 0:
            return embed[:limit - 1] + "…"
        return head + body + marker + shrink_caption(caption, budget)

    def make(self, cid: str, doc: dict, start: float, end: float,
             frames: list[Frame], text: str) -> Chunk:
        """组装带时间戳和帧路径的 Chunk。"""
        return Chunk(
            chunk_id=cid, doc_id=doc["doc_id"], doc_type=self.doc_type,
            chunk_index=0, title=doc["title"], text=text,
            embed_text=self.video_embed_text(doc["title"], start, end, text),
            time=(start, end),
            asset_paths=[frame.asset_path for frame in frames])


# ---------------------------------------------------------------- ffmpeg

def ffmpeg() -> str:
    """返回可用的 ffmpeg 路径。"""
    return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


def extract_frame(video: Path, moment: float, target: Path) -> bytes | None:
    """抽取指定时刻的一帧 JPEG；已有文件则直接复用。"""
    if target.exists() and target.stat().st_size:
        return target.read_bytes()
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg(), "-y", "-loglevel", "error", "-ss", f"{moment:.2f}",
               "-i", str(video), "-frames:v", "1",
               "-vf", r"scale=min(iw\,1280):-2", "-q:v", "4", str(target)]
    completed = subprocess.run(command, capture_output=True)
    if completed.returncode != 0 or not target.exists():
        target.unlink(missing_ok=True)
        return None
    return target.read_bytes()


# ---------------------------------------------------------------- 入口

CHUNKERS = {"markdown": MarkdownChunker, "pdf": PdfChunker,
            "video": VideoChunker}


def chunk_doc(doc: dict) -> list[Chunk]:
    """按文档类型选择 Chunker，切块后清理失效缓存。"""
    chunker = CHUNKERS.get(doc["doc_type"], MarkdownChunker)()
    chunks = chunker.chunk(doc)
    chunker.prune(doc["doc_id"], chunks)
    return chunks


def read_chunks() -> dict[str, list[Chunk]]:
    """读取已有 chunks.json，按 doc_id 分组，用于断点续跑。"""
    if not config.CHUNKS.exists():
        return {}
    grouped: dict[str, list[Chunk]] = {}
    for item in json.loads(config.CHUNKS.read_text(encoding="utf-8")):
        chunk = Chunk.from_dict(item)
        if chunk.doc_id not in grouped:
            grouped[chunk.doc_id] = []
        grouped[chunk.doc_id].append(chunk)
    return grouped


def write_chunks(grouped: dict[str, list[Chunk]],
                 doc_ids: list[str]) -> None:
    """按 parsed_docs 的顺序整体写盘，先写临时文件再替换。"""
    out = []
    for doc_id in doc_ids:
        for chunk in grouped.get(doc_id, []):
            out.append(chunk.to_dict())
    config.CHUNKS.parent.mkdir(parents=True, exist_ok=True)
    temp = config.CHUNKS.parent / (config.CHUNKS.name + ".tmp")
    temp.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    temp.replace(config.CHUNKS)


def build_chunks(doc_id: str | None = None,
                 force: bool = False) -> list[Chunk]:
    """逐篇切块，每完成一篇就写盘；默认跳过已有结果。"""
    docs = json.loads(config.PARSED.read_text(encoding="utf-8"))
    doc_ids = [doc["doc_id"] for doc in docs]
    target = docs
    if doc_id:
        target = [doc for doc in docs if doc["doc_id"] == doc_id]
        if not target:
            raise SystemExit(f"找不到 doc_id: {doc_id}")

    grouped = read_chunks()
    for doc in target:
        current_id = doc["doc_id"]
        if current_id in grouped and not force and doc_id is None:
            continue
        grouped[current_id] = chunk_doc(doc)
        write_chunks(grouped, doc_ids)
        print(f"  {current_id}: {len(grouped[current_id])} 块")

    if not config.CHUNKS.exists():
        write_chunks(grouped, doc_ids)

    out = []
    for current_id in doc_ids:
        out.extend(grouped.get(current_id, []))
    return out


# ---------------------------------------------------------------- 公共

NOISE = {"分享", "扫码分享至微信", "快去粘贴给你的好友吧", "联系方式：",
         "投诉内容：", "提交投诉", "下一篇：", "收件人："}
# 匹配整行日期，如 "2025-10-01"、"2025/1/2"、"2025.10.1"
DATE = re.compile(r"\d{4}[.\-/]\d{1,2}[.\-/]\d{1,2}")
# 匹配整行网址，如 "https://www.sanygroup.com"
URL = re.compile(r"https?://\S+")
# 匹配占位图注，如 "图片1"、"图2"、"image3"
GENERIC_ALT = re.compile(r"^(图片|image|img|photo|图)\s*\d*$", re.IGNORECASE)


def is_noise(text: str) -> bool:
    """过滤网页页脚、联系方式等模板文本。"""
    text = text.strip()
    return (not text or text in NOISE or "@sany.com.cn" in text
            or "下一篇：" in text or "收件人：" in text
            or bool(DATE.fullmatch(text)) or bool(URL.fullmatch(text)))


def main() -> None:
    """命令行入口：默认切全部，可用 --doc 只切一篇。"""
    parser = argparse.ArgumentParser(description="Week6 文档切块")
    parser.add_argument("--doc", help="只处理指定 doc_id")
    parser.add_argument("--force", action="store_true", help="忽略已有结果重跑")
    args = parser.parse_args()

    chunks = build_chunks(args.doc, args.force)
    sizes: dict[str, list[int]] = defaultdict(list)
    for chunk in chunks:
        sizes[chunk.doc_type].append(len(chunk.text))
    print(f"  {len(chunks)} 块 → {config.CHUNKS}")
    for doc_type, values in sizes.items():
        print(f"  {doc_type:9s} {len(values):3d} 块  "
              f"长度 min/avg/max = {min(values)}/"
              f"{sum(values) // len(values)}/{max(values)}")


if __name__ == "__main__":
    main()
