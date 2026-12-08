"""阿里云百炼：ASR / OCR / 多帧画面 Caption / 文本嵌入。"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import base64
import os

from dashscope import (Generation, MultiModalConversation, TextEmbedding,
                       TextReRank)
from dashscope.audio.asr import Recognition, RecognitionCallback
from langchain_core.embeddings import Embeddings

try:
    from PIL import Image
except ImportError:                           # 可选：没有 Pillow 时不压缩图片
    Image = None

try:
    from openai import OpenAI
except ImportError:                           # 可选：没有 openai 时回退到 DashScope
    OpenAI = None

import config

ASR_MODEL = "paraformer-realtime-v2"
OCR_MODEL = "qwen-vl-ocr"
VLM_MODEL = "qwen3-vl-plus"
MAX_IMAGE_BYTES = 8 * 1024 * 1024
BATCH_SIZE = 10

OCR_PROMPT = "Read all the text in the image."
CAPTION_PROMPT = ("用一段中文描述这张图片，供检索用。先说明画面主体，"
                  "再读出图中可见的文字、参数和数字。只输出这一段，不要分点。")

VIDEO_CAPTION_PROMPT = """你是一名资深的视频内容标注员，正在为视频检索系统撰写一段可被向量检索的中文画面描述。

【输入】
- 3 帧画面：按时间顺序分别取自该片段的 10%、50%、90%；
- 每帧画面的 OCR 文字；
- 片段内以及前后相邻的语音转写（ASR-Caption）。

【输出要求】
1. 场景：概括地点、环境、时间、天气和整体氛围（如施工现场、厂房、城市、自然等）。
2. 主体：列出画面中的人物、设备、车辆、建筑、产品等，说明数量、颜色、位置和状态；设备尽量说出类型（履带吊、汽车吊、挖掘机、反应塔、储罐、管道等）。
3. 动作：描述正在发生的事件或动作（吊装、焊接、开挖、组装、采访、演示、行驶等），以及人物与设备之间的交互。
4. 文字：结合 OCR 结果，读出画面中的标题、字幕、参数、数字、品牌和标牌；看不清或没有把握的内容不要编造。
5. 语音：结合 ASR-Caption 补充同一时间段的信息；语音与画面冲突时，以画面为准。
6. 变化：如果 3 帧之间有明显的场景或动作变化，按时间顺序说明变化过程。
7. 风格：使用具体名词和动词，避免“一个场景”“一些设备”“正在进行相关工作”这类空泛表述；不要输出推测性结论。
8. 格式：只输出一段连续的中文描述，不要分点、不要标题、不要解释；长度约 150-300 字。

【ASR-Caption】
{asr}

【画面文字】
{ocr}
"""


@dataclass
class Sentence:
    """ASR 输出的一句话，时间单位是秒。"""

    start: float
    end: float
    text: str


@dataclass
class LLMResult:
    """一次非流式生成的结果与调用信息。"""

    text: str
    model: str
    request_id: str
    usage: dict


@dataclass
class StreamEvent:
    """流式生成的一个文本增量或结束事件。"""

    delta: str
    request_id: str
    usage: dict
    finished: bool


@dataclass
class RerankResult:
    """一次重排的 (原下标, 相关性) 列表与调用信息。"""

    scores: list[tuple[int, float]]
    request_id: str = ""
    usage: dict = field(default_factory=dict)


def require_key() -> None:
    """检查环境变量里的 API Key。"""
    if not os.environ.get("DASHSCOPE_API_KEY", "").strip():
        raise RuntimeError(
            '缺少环境变量 DASHSCOPE_API_KEY：export DASHSCOPE_API_KEY="sk-..."')


def transcribe(wav: Path) -> list[Sentence]:
    """把整段 wav 转成带时间戳的句子。"""
    require_key()
    result = Recognition(model=ASR_MODEL, callback=RecognitionCallback(),
                         format="wav", sample_rate=16000).call(str(wav))
    if result.status_code != 200:
        raise RuntimeError(f"ASR 失败 [{result.status_code}] "
                           f"{getattr(result, 'message', '')}")
    return [Sentence((s.get("begin_time") or 0) / 1000.0,
                     (s.get("end_time") or 0) / 1000.0,
                     str(s.get("text") or "").strip())
            for s in (result.get_sentence() or [])
            if str(s.get("text") or "").strip()]


def chat_result(messages: list[dict],
                temperature: float = 0.2) -> LLMResult:
    """调用通义千问并返回正文、request_id 和 token 用量。"""
    require_key()
    resp = Generation.call(model=config.CHAT_MODEL, messages=messages,
                           result_format="message", temperature=temperature)
    if resp.status_code != 200:
        raise RuntimeError(f"生成失败 [{resp.status_code}] "
                           f"{getattr(resp, 'message', '')}")
    return LLMResult(_content(resp), config.CHAT_MODEL,
                     str(getattr(resp, "request_id", "")), _usage(resp))


def chat_stream(messages: list[dict],
                temperature: float = 0.2) -> Iterator[StreamEvent]:
    """流式调用通义千问，逐段产出文本增量。"""
    require_key()
    resp = Generation.call(model=config.CHAT_MODEL, messages=messages,
                           result_format="message", temperature=temperature,
                           stream=True, incremental_output=True)
    request_id, usage = "", {}
    for chunk in resp:
        if chunk.status_code != 200:
            raise RuntimeError(f"生成失败 [{chunk.status_code}] "
                               f"{getattr(chunk, 'message', '')}")
        request_id = str(getattr(chunk, "request_id", request_id))
        usage = _usage(chunk) or usage
        delta = _content(chunk, strip=False)
        if delta:
            yield StreamEvent(delta, request_id, {}, False)
    yield StreamEvent("", request_id, usage, True)


def _content(resp, strip: bool = True) -> str:
    """从 DashScope 响应里取出正文；流式增量保留原始空格。"""
    choices = getattr(getattr(resp, "output", None), "choices", None) or []
    if not choices:
        return ""
    text = str(getattr(choices[0].message, "content", "") or "")
    return text.strip() if strip else text


def _usage(resp) -> dict:
    """把 DashScope 的 usage 统一成字典。"""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return dict(usage)
    keys = ("input_tokens", "output_tokens", "total_tokens")
    return {key: getattr(usage, key) for key in keys if hasattr(usage, key)}


def rerank(query: str, documents: list[str],
           top_n: int | None = None,
           instruct: str | None = None) -> RerankResult:
    """调用百炼 qwen3-rerank，返回按相关性排序的 (原下标, 分数)。"""
    require_key()
    if not documents:
        return RerankResult([])
    resp = TextReRank.call(
        model=config.RERANK_MODEL, query=query, documents=documents,
        top_n=top_n, return_documents=False,
        instruct=instruct or config.RERANK_INSTRUCT)
    if resp.status_code != 200:
        raise RuntimeError(f"重排失败 [{resp.status_code}] "
                           f"{getattr(resp, 'message', '')}")
    results = getattr(getattr(resp, "output", None), "results", None) or []
    scores = []
    for item in results:
        index = (item.get("index") if isinstance(item, dict)
                 else getattr(item, "index", None))
        score = (item.get("relevance_score") if isinstance(item, dict)
                 else getattr(item, "relevance_score", None))
        if index is None or score is None:
            continue
        scores.append((int(index), float(score)))
    return RerankResult(scores, str(getattr(resp, "request_id", "")),
                        _usage(resp))


def caption_image(data: bytes) -> str:
    """调用低成本 VLM 生成一句图注。"""
    require_key()
    prompt = CAPTION_PROMPT
    if OpenAI is None:
        return _call([data], prompt, VLM_MODEL)

    image_url = (f"data:{_media_type(data)};base64,"
                 f"{base64.b64encode(data).decode()}")
    client = OpenAI(api_key=os.environ["DASHSCOPE_API_KEY"].strip(),
                    base_url=config.CAPTION_BASE_URL)
    response = client.chat.completions.create(
        model=config.CAPTION_MODEL,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": prompt}]}],
        max_tokens=300)
    return (response.choices[0].message.content or "").strip()


def ocr_image(data: bytes) -> str:
    """识别一帧画面里的全部文字。"""
    return _call([data], OCR_PROMPT, OCR_MODEL)


def caption_frames(images: list[bytes], ocr_texts: list[str],
                   asr_text: str) -> str:
    """3 帧画面 + 3 段 OCR + ASR 上下文 → 一段 chunk 画面描述。"""
    ocr = "\n".join(f"第{index + 1}帧：{text or '（无）'}"
                    for index, text in enumerate(ocr_texts))
    prompt = VIDEO_CAPTION_PROMPT.format(asr=asr_text or "（无）", ocr=ocr)
    return _call([compress_image(image) for image in images],
                 prompt, VLM_MODEL)


def compress_image(data: bytes,
                   short_side: int = config.CAPTION_SHORT_SIDE) -> bytes:
    """等比例压缩到短边 512 像素，返回 JPEG 字节；无 Pillow 时原样返回。"""
    if Image is None:
        return data
    with Image.open(BytesIO(data)) as image:
        image = image.convert("RGB")
        scale = short_side / min(image.size)
        if scale < 1:
            size = (round(image.width * scale), round(image.height * scale))
            image = image.resize(size, Image.Resampling.LANCZOS)
        output = BytesIO()
        image.save(output, format="JPEG", quality=85)
        return output.getvalue()


def _call(images: list[bytes], prompt: str, model: str,
          timeout: float = 90.0) -> str:
    """调用一次多模态接口并返回文本。"""
    require_key()
    if any(len(img) > MAX_IMAGE_BYTES for img in images):
        raise ValueError("图片超过 8 MB，调小 dpi 或帧尺寸")

    content = [{"image": f"data:{_media_type(img)};base64,"
                          f"{base64.b64encode(img).decode()}"}
               for img in images]
    content.append({"text": prompt})
    resp = MultiModalConversation.call(
        model=model, messages=[{"role": "user", "content": content}],
        timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"{model} 调用失败 [{resp.status_code}] "
                           f"{getattr(resp, 'message', '')}")

    parts = resp.output.choices[0].message.content
    if isinstance(parts, str):
        return parts.strip()
    for part in parts:
        if isinstance(part, dict) and part.get("text"):
            return str(part["text"]).strip()
    return ""


def _media_type(data: bytes) -> str:
    """按文件头判断图片 MIME 类型。"""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:3] == b"GIF":
        return "image/gif"
    return "image/jpeg"


class DashScopeEmbeddings(Embeddings):
    """按 10 条一批调用百炼嵌入接口。"""

    def __init__(self, model: str = config.EMBED_MODEL,
                 dimension: int = config.EMBED_DIM,
                 instruct: str = config.QUERY_INSTRUCT) -> None:
        """保存模型参数并检查 Key。"""
        require_key()
        self.api_key = os.environ["DASHSCOPE_API_KEY"].strip()
        self.model, self.dimension = model, dimension
        self.instruct = instruct

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """分批嵌入文档。"""
        out: list[list[float]] = []
        for i in range(0, len(texts), BATCH_SIZE):
            out.extend(self._call(texts[i:i + BATCH_SIZE], "document"))
        return out

    def embed_query(self, text: str) -> list[float]:
        """嵌入一条查询，并加上检索任务指令。"""
        return self._call([text], "query", self.instruct)[0]

    def _call(self, texts: list[str], text_type: str,
              instruct: str | None = None) -> list[list[float]]:
        """调用一次接口并返回向量列表。"""
        resp = TextEmbedding.call(
            api_key=self.api_key, model=self.model, input=texts,
            dimension=self.dimension, text_type=text_type,
            instruct=instruct if text_type == "query" else None)
        if resp.status_code != 200:
            raise RuntimeError(f"嵌入失败 [{resp.status_code}] "
                               f"{getattr(resp, 'message', '')}")
        return [item["embedding"] for item in resp.output["embeddings"]]
