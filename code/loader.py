"""把新闻、PDF 和视频解析成统一的 ParsedDoc。

Loader 只负责读取原始文件、抽取内容并保留来源信息；
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha1
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import argparse
import json
import re
import shutil
import subprocess
import wave

import imageio_ffmpeg


import pymupdf

import config
import serve_api


# ---------------------------------------------------------------- 文本工具

# 匹配零宽字符（网页正文里常见的不可见字符，如 U+200B）
ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
# 匹配连续空格、制表符、不间断空格、全角空格，如 "a   b" 中间那段
SPACES = re.compile(r"[ \t\xa0\u3000]+")


def decode(data: bytes) -> str:
    """按 UTF-8、UTF-8 BOM、GB18030 依次尝试解码。"""
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def clean(text: str) -> str:
    """反转义 HTML 实体、去零宽字符并压缩空白。"""
    text = ZERO_WIDTH.sub("", unescape(str(text)).replace("\r\n", "\n"))
    lines = [SPACES.sub(" ", line).strip() for line in text.split("\n")]
    # 连续三个以上换行压成两个，即"段落最多空一行"
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def render_table(rows: Any) -> str:
    """把二维表格转成 Markdown 表格。"""
    rows = [[clean(cell).replace("|", "\\|") for cell in row]
            for row in (rows or []) if row]
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    head, *body = rows
    lines = ["| " + " | ".join(head) + " |",
             "| " + " | ".join("---" for _ in range(width)) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def suffix_of(path: str, content_type: str = "") -> str:
    """优先按 Content-Type、其次按路径后缀决定图片扩展名。"""
    kind = (content_type or "").split(";")[0].strip().lower()
    known = {"image/png": ".png", "image/jpeg": ".jpg",
             "image/gif": ".gif", "image/webp": ".webp"}
    if kind in known:
        return known[kind]
    ext = Path(path).suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}:
        return ".jpg" if ext == ".jpeg" else ext
    return ".png"


# ---------------------------------------------------------------- 数据结构

@dataclass
class Block:
    """一个原始内容单元：标题、正文、表格、图片或转写。"""

    FIELDS = ("order", "type", "content", "origin", "page", "time",
              "asset_path", "source_url", "caption", "heading_path",
              "is_heading")

    type: str
    content: Any = None
    order: int = -1
    origin: str = ""                           # 仅派生内容：asr / frame
    page: int | None = None
    time: tuple[float, float] | None = None
    asset_path: str | None = None
    source_url: str | None = None              # 图片原始地址
    caption: str | None = None                 # 源文件自带的图注，不含生成式 Caption
    heading_path: list[str] = field(default_factory=list)
    is_heading: bool = False

    def to_dict(self) -> dict:
        """按固定字段输出，保证每个块结构一致。"""
        return {name: getattr(self, name) for name in self.FIELDS}


@dataclass
class ParsedDoc:
    """一篇文档 = 元数据 + 全文 + 有序的原始块。"""

    doc_id: str
    source_path: str
    doc_type: str
    title: str
    blocks: list[Block] = field(default_factory=list) ## ⭐️⭐️
    metadata: dict = field(default_factory=dict) ## Others
    doc_content: str = "" ## ⭐️
    parse_meta: dict = field(default_factory=dict) 

    def to_dict(self) -> dict:
        """按固定字段输出整篇文档。"""
        return {
            "doc_id": self.doc_id,
            "source_path": self.source_path,
            "doc_type": self.doc_type,
            "title": self.title,
            "metadata": self.metadata,
            "doc_content": self.doc_content,
            "blocks": [block.to_dict() for block in self.blocks],
            "parse_meta": self.parse_meta,
        }


def render_content(blocks: list[Block]) -> str:
    """把块按顺序拼成可阅读的全文。"""
    parts = []
    for block in blocks:
        if block.type == "table":
            text = render_table(block.content)
        elif block.type == "image":
            label = block.caption or "图片"
            src = block.asset_path or block.source_url or ""
            text = f"![{label}]({src})" if src else f"[图片：{label}]"
        elif block.is_heading:
            level = min(max(len(block.heading_path), 1), 6)
            text = "#" * level + " " + str(block.content or "")
        else:
            text = str(block.content or "")
        if text.strip():
            parts.append(text.strip())
    return "\n\n".join(parts) + ("\n" if parts else "")


# ---------------------------------------------------------------- Loader 公共层

class BaseLoader:
    """
    Loader 公共骨架：解析入口、标题和文档级元数据。
    1. 属性： 类所拥有的信息（人：年龄、出生日期、性别）
    2. 方法： 这个类所掌握的能力（老师：批改作业、发卷子；）
    3. 类： class， class Person.
    """

    doc_type = "" ## 等效于：         self.doc_type = ""


    def __init__(self) -> None:
        """初始化告警和当前文档 ID。"""
        self.warnings: list[str] = []
        self.doc_id = ""
        # self.doc_type = ""

    def load(self, path: Path, assets_dir: Path, doc_id: str) -> ParsedDoc:
        """解析文件并组装成 ParsedDoc。"""
        path = Path(path)
        self.doc_id = doc_id
        assets_dir.mkdir(parents=True, exist_ok=True)
        blocks = self.parse(path, assets_dir) ## 特异性操作。
        for order, block in enumerate(blocks): ## 加索引。
            block.order = order
        return ParsedDoc(
            doc_id=doc_id,
            source_path=self.source_path(path),
            doc_type=self.doc_type,
            title=self.title(path, blocks),
            blocks=blocks,
            metadata=self.extra_metadata(path, blocks),
            doc_content=render_content(blocks),
            parse_meta={"loader": type(self).__name__,
                        "warnings": list(self.warnings)})

    @staticmethod
    def source_path(path: Path) -> str:
        """优先返回相对课程根目录的路径。"""
        try:
            return str(path.relative_to(config.ROOT))
        except ValueError:
            return str(path)

    def parse(self, path: Path, assets_dir: Path) -> list[Block]:
        """子类实现：把文件解析成 Block 列表。"""
        # pass 
        raise NotImplementedError

    def title(self, path: Path, blocks: list[Block]) -> str:
        """取第一个标题，没有就用文件名。"""
        for block in blocks:
            if block.is_heading:
                return str(block.content)
        return path.stem

    def extra_metadata(self, path: Path, blocks: list[Block]) -> dict:
        """返回文档级元数据。"""
        return {"images": sum(1 for block in blocks if block.type == "image")}

    def warn(self, message: str) -> None:
        """
        1. 记录一条告警。;
        2. 除了Warning，需要给各种报错信息（Error）。
        """
        self.warnings.append(message)


# ---------------------------------------------------------------- Markdown

class MarkdownLoader(BaseLoader):
    """Markdown：按标题、代码块、表格和段落切成块。
    正则表达式： 用来去匹配（检索）文字中的符合特定要求的一部分文字。
    实用性 技能： 了解到什么程度（了解到 知道什么情况下要用到他！找一些文本中格式比较固定的内容~）
    https://www.runoob.com/regexp/regexp-syntax.html 。 
    """

    doc_type = "markdown"

    # 匹配标题行，如 "## 产品参数" → 组1="##"，组2="产品参数"
    HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
    # 匹配代码块围栏，如 "```python" → 组2="```"，组3="python"
    FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
    # 匹配表格分隔行，如 "| --- | :---: |"
    TABLE_SEP = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")
    # 匹配图片，如 "![图1](assets/a.png)" → 组1="图1"，组2="assets/a.png"
    IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
    # 匹配行首引用符号，如 "> 引用内容" 开头的 "> "
    QUOTE = re.compile(r"^\s*>\s?")

    def __init__(self) -> None:
        """初始化解析状态。"""
        super().__init__() ## 集成父类-BaseLoader
        self.blocks: list[Block] = []
        self.buffer: list[str] = []
        self.headings: list[str] = []
        self.source_dir = Path.cwd()
        self.assets_dir = Path.cwd()

    def parse(self, path: Path, assets_dir: Path) -> list[Block]:
        """逐行解析标题、代码块、表格和段落。"""
        self.blocks, self.buffer, self.headings = [], [], []
        self.source_dir, self.assets_dir = path.parent, assets_dir
        lines = decode(path.read_bytes()).splitlines()
        index = 0

        while index < len(lines):
            line = lines[index]
            fence_match = self.FENCE.match(line)
            heading_match = self.HEADING.match(line)
            if fence_match:
                self.flush()
                fence = fence_match.group(2)[0] * 3
                index += 1
                code = []
                while index < len(lines) and not lines[index].lstrip().startswith(fence):
                    code.append(lines[index])
                    index += 1
                self.blocks.append(Block(
                    type="text", content="\n".join(code).rstrip(),
                    heading_path=self.heading_path()))
                index += 1
            elif heading_match:
                self.flush()
                level = len(heading_match.group(1)) ## H1、H2、H3
                title = clean(heading_match.group(2))
                if title:
                    self.headings = self.headings[:level - 1] + [title]
                    self.blocks.append(Block(
                        type="text", content=title,
                        heading_path=self.heading_path(), is_heading=True))
                index += 1
            elif line.lstrip().startswith("|") and index + 1 < len(lines) \
                    and self.TABLE_SEP.match(lines[index + 1]):
                # 表格必须先于段落判断，否则表头会被当成正文。
                self.flush()
                rows = []
                while index < len(lines) and lines[index].lstrip().startswith("|"):
                    if not self.TABLE_SEP.match(lines[index]):
                        rows.append([clean(cell) for cell in
                                     lines[index].strip().strip("|").split("|")])
                    index += 1
                if rows:
                    self.blocks.append(Block(
                        type="table", content=rows,
                        heading_path=self.heading_path()))
            else:
                if line.strip():
                    self.buffer.append(self.QUOTE.sub("", line))
                else:
                    self.flush()
                index += 1

        self.flush()
        return self.blocks

    def flush(self) -> None:
        """把缓冲的段落刷成块。"""
        if self.buffer:
            self.blocks.extend(self.paragraph("\n".join(self.buffer)))
            self.buffer.clear()

    def paragraph(self, text: str) -> list[Block]:
        """把段落拆成文本块和图片块。"""
        text = clean(text)
        if not text:
            return []
        blocks: list[Block] = []
        position = 0
        for match in self.IMAGE.finditer(text):
            before = clean(text[position:match.start()])
            if before:
                blocks.append(Block(type="text", content=before,
                                    heading_path=self.heading_path()))
            source = match.group(2)
            blocks.append(Block(
                type="image", caption=clean(match.group(1)) or None,
                source_url=source,
                asset_path=self.save_image(source),
                heading_path=self.heading_path()))
            position = match.end()
        tail = clean(text[position:])
        if tail:
            blocks.append(Block(type="text", content=tail,
                                heading_path=self.heading_path()))
        return blocks

    def save_image(self, source: str) -> str | None:
        """下载或复制图片到 assets，返回相对路径。"""
        try:
            data, suffix = self.read_image(source)
        except Exception as error:
            self.warn(f"图片获取失败（{error}）：{source}")
            return None
        name = f"img_{sha1(source.encode()).hexdigest()[:12]}{suffix}"
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        (self.assets_dir / name).write_bytes(data)
        return f"assets/{name}"

    def read_image(self, source: str) -> tuple[bytes, str]:
        """读取远程或本地图片，返回字节和扩展名。"""
        if source.startswith(("http://", "https://")):
            request = Request(source, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(request, timeout=15) as response:
                return response.read(), suffix_of(
                    urlparse(source).path,
                    response.headers.get("Content-Type", ""))
        path = Path(source)
        path = path if path.is_absolute() else (self.source_dir / path).resolve()
        return path.read_bytes(), suffix_of(path.suffix)

    def heading_path(self) -> list[str]:
        """返回当前标题路径。"""
        return list(self.headings)


# ---------------------------------------------------------------- PDF

@dataclass
class PdfItem:
    """PDF 页面上的一个元素，用于统一排序。"""

    kind: str
    bbox: tuple[float, float, float, float]
    payload: Any = None
    size: float = 0.0
    level: int = 0


class PdfLoader(BaseLoader):
    """PDF：逐页抽取文本、表格和图片，扫描页保存整页图。"""

    doc_type = "pdf"
    HEADING_RATIO = 1.15
    MIN_IMAGE_PX = 96
    MIN_TABLE_ROWS = 2
    MIN_TABLE_COLS = 2
    SCAN_DENSITY = 0.5

    def __init__(self) -> None:
        """初始化页数、扫描页计数和标题栈。"""
        super().__init__()
        self.page_count = 0
        self.scanned_pages = 0
        self.pdf_title = ""
        self.headings: list[str] = []
        self.image_seq = 0
        self.image_xrefs: set[int] = set()

    def parse(self, path: Path, assets_dir: Path) -> list[Block]:
        """逐页抽取文本、表格和图片，并还原阅读顺序。"""
        self.headings, self.image_seq, self.image_xrefs = [], 0, set()
        self.scanned_pages = 0
        document = pymupdf.open(path)
        try:
            self.page_count = document.page_count
            self.pdf_title = str(
                (document.metadata or {}).get("title") or "").strip()
            pages = [self.read_page(document, index, assets_dir)
                     for index in range(document.page_count)]
            body = self.body_size(pages)
            levels = self.heading_levels(pages, body)
            self.mark_headings(pages, levels)
            blocks: list[Block] = []
            for page_number, items in enumerate(pages, start=1):
                blocks.extend(self.emit_page(items, page_number))
            return blocks
        finally:
            document.close()

    def read_page(self, document, index: int,
                  assets_dir: Path) -> list[PdfItem]:
        """读取一页的文本、表格和图片；扫描页保存整页图片待后续 OCR。"""
        page = document[index]
        page_number = index + 1
        items: list[PdfItem] = []
        for raw in page.get_text("dict").get("blocks", []):
            if raw.get("type") != 0:
                continue
            text, size = self.block_text(raw)
            if text:
                items.append(PdfItem("text", tuple(raw["bbox"]), text, size))

        chars = sum(len(str(item.payload)) for item in items
                    if item.kind == "text")
        if self.looks_scanned(page, chars):
            self.scanned_pages += 1
            asset_path = self.save_page(page, page_number, assets_dir)
            items.append(PdfItem("image", tuple(page.rect),
                                 {"asset_path": asset_path}))
            return items

        boxes: list[tuple] = []
        for table in self.find_tables(page):
            rows = self.table_rows(table)
            if len(rows) < self.MIN_TABLE_ROWS:
                continue
            if max(len(row) for row in rows) < self.MIN_TABLE_COLS:
                continue
            box = tuple(table.bbox)
            boxes.append(box)
            items.append(PdfItem("table", box, rows))

        # 表格区域里的文本已经被结构化，保留会造成块级重复。
        items = [item for item in items
                 if item.kind != "text" or not self.inside(item.bbox, boxes)]
        items.extend(self.read_images(document, page, page_number, assets_dir))
        return items

    def emit_page(self, items: list[PdfItem],
                  page_number: int) -> list[Block]:
        """按阅读顺序把页面元素转成 Block。"""
        blocks = []
        for item in sorted(items, key=lambda it: (round(it.bbox[1] / 8),
                                                  it.bbox[0])):
            if item.kind == "text":
                text = str(item.payload)
                if item.level:
                    self.headings = self.headings[:item.level - 1] + [text]
                    blocks.append(Block(
                        type="text", content=text, page=page_number,
                        heading_path=list(self.headings), is_heading=True))
                else:
                    blocks.append(Block(
                        type="text", content=text, page=page_number,
                        heading_path=list(self.headings)))
            elif item.kind == "table":
                blocks.append(Block(
                    type="table", content=item.payload, page=page_number,
                    heading_path=list(self.headings)))
            else:
                blocks.append(Block(
                    type="image", page=page_number,
                    asset_path=item.payload["asset_path"],
                    heading_path=list(self.headings)))
        return blocks

    def save_page(self, page, page_number: int, assets_dir: Path) -> str:
        """把扫描页渲染成 JPEG，供后续 OCR / Caption 使用。"""
        name = f"{self.doc_id}_p{page_number}_page.jpg"
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / name).write_bytes(
            page.get_pixmap(dpi=150).tobytes("jpeg", jpg_quality=85))
        return f"assets/{name}"

    def find_tables(self, page) -> list:
        """返回页面上的表格对象。"""
        if not hasattr(page, "find_tables"):
            return []
        try:
            return list(page.find_tables().tables)
        except Exception as error:
            self.warn(f"表格识别失败：{error}")
            return []

    @staticmethod
    def table_rows(table) -> list[list[str]]:
        """把表格转成补齐列宽的二维字符串数组。"""
        try:
            raw = table.extract()
        except Exception:
            return []
        rows = [[clean(cell or "") for cell in row] for row in raw if row]
        rows = [row for row in rows if any(row)]
        width = max((len(row) for row in rows), default=0)
        return [row + [""] * (width - len(row)) for row in rows]

    def read_images(self, document, page, page_number: int,
                    assets_dir: Path) -> list[PdfItem]:
        """抽取页面图片并落盘。"""
        if not hasattr(page, "get_image_info"):
            return []
        try:
            infos = page.get_image_info(xrefs=True)
        except Exception as error:
            self.warn(f"第 {page_number} 页图片信息读取失败：{error}")
            return []
        items = []
        for info in infos:
            width = int(info.get("width", 0))
            height = int(info.get("height", 0))
            if width < self.MIN_IMAGE_PX or height < self.MIN_IMAGE_PX:
                continue
            xref = int(info.get("xref", 0))
            if xref and xref in self.image_xrefs:
                continue
            if xref:
                self.image_xrefs.add(xref)
            asset_path = self.save_image(
                document, xref, page_number, assets_dir)
            if asset_path:
                items.append(PdfItem(
                    "image", tuple(info["bbox"]), {"asset_path": asset_path}))
        return items

    def save_image(self, document, xref: int, page_number: int,
                   assets_dir: Path) -> str | None:
        """把一张 PDF 图片写到 assets，返回相对路径。"""
        if not xref:
            return None
        try:
            image = document.extract_image(xref)
        except Exception as error:
            self.warn(f"第 {page_number} 页图片抽取失败：{error}")
            return None
        self.image_seq += 1
        ext = image.get("ext", "png")
        ext = "jpg" if ext == "jpeg" else ext
        name = f"{self.doc_id}_p{page_number}_{self.image_seq:02d}.{ext}"
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / name).write_bytes(image["image"])
        return f"assets/{name}"

    @staticmethod
    def block_text(raw: dict) -> tuple[str, float]:
        """把一个 PDF 文本块拼成字符串，并返回最大字号。"""
        parts = []
        size = 0.0
        for line in raw.get("lines", []):
            spans = line.get("spans", [])
            parts.append("".join(span.get("text", "") for span in spans))
            for span in spans:
                size = max(size, float(span.get("size", 0.0)))
        return clean("\n".join(parts)), size

    @staticmethod
    def body_size(pages: list[list[PdfItem]]) -> float:
        """按字符数加权统计正文字号。"""
        counts: dict[float, int] = {}
        for items in pages:
            for item in items:
                if item.kind == "text" and item.size > 0:
                    key = round(item.size, 1)
                    counts[key] = counts.get(key, 0) + len(str(item.payload))
        return max(counts, key=counts.get) if counts else 10.0

    def heading_levels(self, pages: list[list[PdfItem]],
                       body: float) -> dict[float, int]:
        """按字号从大到小映射标题级别。"""
        sizes = sorted({
            round(item.size, 1) for items in pages for item in items
            if item.kind == "text" and item.size >= body * self.HEADING_RATIO
        }, reverse=True)
        return {size: index + 1 for index, size in enumerate(sizes[:6])}

    def mark_headings(self, pages: list[list[PdfItem]],
                      levels: dict[float, int]) -> None:
        """给文本元素标注标题级别。"""
        for items in pages:
            for item in items:
                if item.kind != "text":
                    continue
                item.level = levels.get(round(item.size, 1), 0)
                if item.level and not self.looks_like_heading(str(item.payload)):
                    item.level = 0

    @staticmethod
    def looks_like_heading(text: str) -> bool:
        """用长度和字符类型过滤版面噪声。"""
        text = text.strip()
        if not text or "\n" in text or len(text) > 40:
            return False
        letters = [char for char in text if char.isalnum()]
        return len(letters) >= 2 and any(char.isalpha() for char in text)

    def looks_scanned(self, page, chars: int) -> bool:
        """文本密度过低且页面上有图或矢量内容时，视为扫描页。"""
        area = abs(page.rect.width * page.rect.height) / 5184.0
        if chars / max(area, 1e-6) >= self.SCAN_DENSITY:
            return False
        return bool(page.get_images()) or bool(page.get_drawings())

    @staticmethod
    def inside(box: tuple, boxes: list[tuple]) -> bool:
        """用中心点判断文本块是否落在表格区域内。"""
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)

    def title(self, path: Path, blocks: list[Block]) -> str:
        """优先用 PDF 元数据里的标题。"""
        return self.pdf_title or super().title(path, blocks)

    def extra_metadata(self, path: Path, blocks: list[Block]) -> dict:
        """返回页数、扫描页数、表格数和图片数。"""
        metadata = super().extra_metadata(path, blocks)
        metadata.update({
            "pages": self.page_count,
            "scanned_pages": self.scanned_pages,
            "tables": sum(1 for block in blocks if block.type == "table"),
            "images": sum(1 for block in blocks if block.type == "image"),
        })
        return metadata


# ---------------------------------------------------------------- 视频

class VideoLoader(BaseLoader):
    """视频：音频转写 + 场景切分；抽帧与 Caption 留给 Chunker。"""

    doc_type = "video"

    def __init__(self, source: dict | None = None) -> None:
        """初始化时长、ASR、场景、分辨率和素材信息。"""
        super().__init__()
        self.source = source or {}
        self.duration = 0.0
        self.resolution = ""
        self.sentences: list[serve_api.Sentence] = []
        self.scenes: list[tuple[float, float]] = []

    def parse(self, path: Path, assets_dir: Path) -> list[Block]:
        """抽音频、转写并检测场景，只输出 ASR 句子块。"""
        config.WORK.mkdir(parents=True, exist_ok=True)
        wav = config.WORK / f"{self.doc_id}.wav"
        try:
            self.extract_audio(path, wav)
            self.duration = self.wav_duration(wav)
            self.sentences = serve_api.transcribe(wav)
        finally:
            wav.unlink(missing_ok=True)
        if self.duration <= 0:
            self.duration = self.video_duration(path)
        self.scenes = self.detect_scenes(path, self.duration)
        self.resolution = self.probe_resolution(path)
        if not self.resolution:
            self.warn("无法读取视频分辨率")
        return [Block(type="transcript", content=sentence.text, origin="asr",
                      time=(round(sentence.start, 2),
                            round(sentence.end, 2)))
                for sentence in self.sentences]

    def extra_metadata(self, path: Path, blocks: list[Block]) -> dict:
        """返回体积、分辨率、链接、ASR 全文和场景等解析信息。"""
        size_bytes = self.source.get("size_bytes") or path.stat().st_size
        meta = self.source.get("metadata") or {}
        return {
            "duration_sec": round(self.duration, 2),
            "size_mb": round(size_bytes / 1024 / 1024, 1),
            "resolution": self.resolution,
            "url": self.source.get("source_url") or self.source.get("url", ""),
            "platform": meta.get("platform") or self.source.get("publisher", ""),
            "media_type": meta.get("media_type") or self.source.get("format", ""),
            "source_type": meta.get("source_type", ""),
            "asr_model": serve_api.ASR_MODEL,
            "asr_sentences": len(self.sentences),
            "asr_content": render_content(blocks),
            "scene_threshold": config.SCENE_THRESHOLD,
            "scene_count": len(self.scenes),
            "scenes": [[round(start, 2), round(end, 2)]
                       for start, end in self.scenes],
            "transcript_blocks": len(blocks),
        }

    @classmethod
    def detect_scenes(cls, video: Path,
                      duration: float) -> list[tuple[float, float]]:
        """用 ffmpeg 场景检测切出 (start, end) 列表。"""
        if duration <= 0:
            return []
        command = [cls.ffmpeg(), "-hide_banner", "-i", str(video), "-an",
                   "-vf", f"select='gt(scene,{config.SCENE_THRESHOLD})',showinfo",
                   "-f", "null", "-"]
        stderr = subprocess.run(command, capture_output=True, text=True).stderr
        # 匹配 ffmpeg 输出的切点时间，如 "pts_time:12.34"
        cuts = sorted({float(moment) for moment in
                       re.findall(r"pts_time:([\d.]+)", stderr)})
        edges = [0.0]
        for cut in cuts:
            if 0.5 < cut < duration - 0.5:
                edges.append(cut)
        edges.append(duration)
        return list(zip(edges, edges[1:]))

    @classmethod
    def probe_resolution(cls, video: Path) -> str:
        """读取视频分辨率，如 1920x1080；读不到返回空串。"""
        stderr = subprocess.run([cls.ffmpeg(), "-hide_banner", "-i", str(video)],
                                capture_output=True, text=True).stderr
        match = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", stderr)
        return f"{match.group(1)}x{match.group(2)}" if match else ""

    @classmethod
    def extract_audio(cls, source: Path, target: Path) -> None:
        """把视频音轨转成 16 kHz 单声道 wav。"""
        command = [cls.ffmpeg(), "-y", "-loglevel", "error", "-i", str(source),
                   "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(target)]
        if subprocess.run(command, capture_output=True).returncode != 0:
            raise RuntimeError("ffmpeg 抽音频失败")

    @staticmethod
    def wav_duration(wav: Path) -> float:
        """读取 wav 的时长（秒）。"""
        with wave.open(str(wav), "rb") as handle:
            return handle.getnframes() / float(handle.getframerate())

    @classmethod
    def video_duration(cls, video: Path) -> float:
        """从 ffmpeg 输出里解析视频时长（秒）。"""
        stderr = subprocess.run([cls.ffmpeg(), "-hide_banner", "-i", str(video)],
                                capture_output=True, text=True).stderr
        # 匹配 ffmpeg 输出的时长，如 "Duration: 00:03:25.60"
        match = re.search(r"Duration: (\d+):(\d+):(\d+\.?\d*)", stderr)
        if not match:
            return 0.0
        return (int(match.group(1)) * 3600 + int(match.group(2)) * 60
                + float(match.group(3)))

    @staticmethod
    def ffmpeg() -> str:
        """返回可用的 ffmpeg 路径。"""
        executable = shutil.which("ffmpeg")
        if executable:
            return executable
        if imageio_ffmpeg:
            return imageio_ffmpeg.get_ffmpeg_exe()
        raise RuntimeError("需要 ffmpeg：brew install ffmpeg "
                           "或 pip install imageio-ffmpeg")


# ---------------------------------------------------------------- 语料编排

class Corpus:
    """按 index.json 发现语料，逐篇解析并增量落盘。"""

    KINDS = ("news", "product", "video")
    LOADERS = {"news": MarkdownLoader, "product": PdfLoader,
               "video": VideoLoader}

    @staticmethod
    def index() -> dict:
        """读取素材清单。"""
        return json.loads(config.INDEX.read_text(encoding="utf-8"))

    @classmethod
    def valid_ids(cls) -> set[str]:
        """返回 index 中所有 ready 素材的 ID。"""
        return {asset["id"] for asset in cls.index().get("assets", [])
                if asset.get("status") == "ready" and asset.get("id")}

    @classmethod
    def assets(cls, kind: str) -> list[dict]:
        """返回某类可解析的素材，并补上绝对路径。"""
        data = cls.index()
        base = (config.ROOT / data.get("path_base", "code/")).resolve()
        out = []
        for asset in data.get("assets", []):
            if asset.get("type") != kind or asset.get("status") != "ready":
                continue
            if not asset.get("local_path"):
                print(f"  ! {asset.get('id')}: 缺少 local_path")
                continue
            path = Path(asset["local_path"])
            path = path if path.is_absolute() else (base / path).resolve()
            if not path.exists():
                print(f"  ! {asset.get('id')}: 文件不存在 {path}")
                continue
            item = dict(asset)
            item["path"] = path
            out.append(item)
        return sorted(out, key=lambda asset: asset["id"])

    @staticmethod
    def make_loader(asset: dict) -> BaseLoader:
        """按素材类型创建 Loader，视频附带链接等原始信息。"""
        loader = Corpus.LOADERS[asset["type"]]()
        if isinstance(loader, VideoLoader):
            loader.source = asset
        return loader

    @staticmethod
    def read() -> list[dict]:
        """读取已有的解析结果。"""
        if not config.PARSED.exists():
            return []
        return json.loads(config.PARSED.read_text(encoding="utf-8"))

    @staticmethod
    def write(docs: list[dict]) -> None:
        """按 doc_id 排序后写回 JSON。"""
        config.PARSED.parent.mkdir(parents=True, exist_ok=True)
        docs = sorted(docs, key=lambda doc: doc["doc_id"])
        config.PARSED.write_text(
            json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def metadata(asset: dict) -> dict:
        """取 index 中除路径外的文档级元数据。"""
        keys = ("source_url", "published_at", "publisher", "category",
                "format", "language", "summary")
        out = {key: asset[key] for key in keys if asset.get(key)}
        out.update(asset.get("metadata") or {})
        return out

    def parse_file(self, asset: dict, by_id: dict) -> None:
        """解析一个素材；失败只打印，不影响其他素材。"""
        doc_id, kind = asset["id"], asset["type"]
        try:
            document = self.make_loader(asset).load(
                asset["path"], config.ASSETS, doc_id)
        except Exception as error:
            print(f"  ! {doc_id}: {type(error).__name__}: {error}")
            return
        document.title = asset.get("title") or document.title
        document.metadata.update(self.metadata(asset))
        by_id[doc_id] = document.to_dict()
        # 每篇落盘一次，长视频中断时已完成的结果不会丢。
        self.write(list(by_id.values()))
        print(f"  [{kind}] {asset['path'].name[:46]} → {len(document.blocks)} 块")

    def load(self, force: bool = False, only: str | None = None,
             limit: int | None = None) -> list[dict]:
        """解析三类语料，按文档增量落盘。"""
        kinds = [only] if only else list(self.KINDS)
        docs = [] if force and not only else self.read()
        if force and only:
            docs = [doc for doc in docs
                    if not doc["doc_id"].startswith(f"{only}-")]
        valid = self.valid_ids()
        by_id = {doc["doc_id"]: doc for doc in docs
                 if doc["doc_id"] in valid}

        for kind in kinds:
            assets = self.assets(kind)
            if limit:
                assets = assets[:limit]
            pending = [asset for asset in assets
                       if force or asset["id"] not in by_id]
            # 只有视频 ASR 需要外部模型；PDF 与新闻全程本地解析。
            if pending and kind == "video":
                serve_api.require_key()
            for asset in pending:
                self.parse_file(asset, by_id)
        return sorted(by_id.values(), key=lambda doc: doc["doc_id"])


KINDS = Corpus.KINDS


def load_corpus(force: bool = False, only: str | None = None,
                limit: int | None = None) -> list[dict]:
    """解析三类语料并返回全部文档。"""
    return Corpus().load(force=force, only=only, limit=limit)


def main() -> None:
    """命令行入口：按类型解析语料。"""
    parser = argparse.ArgumentParser(description="Week6 语料解析")
    parser.add_argument("--only", choices=KINDS, help="只解析某一类")
    parser.add_argument("--force", action="store_true", help="忽略已有结果重跑")
    parser.add_argument("--limit", type=int, help="每类只处理前 N 个文件")
    args = parser.parse_args()

    docs = load_corpus(force=args.force, only=args.only, limit=args.limit)
    by_type: dict[str, int] = {}
    for doc in docs:
        by_type[doc["doc_type"]] = by_type.get(doc["doc_type"], 0) + 1
    print(f"\n  {len(docs)} 篇 / "
          f"{sum(len(doc['blocks']) for doc in docs)} 块 → {config.PARSED}")
    print(f"  类型分布：{by_type}")


if __name__ == "__main__":
    main()
