# SanyRag · 三一重工 RAG 知识库问答

面向三一重工产品文档、行业新闻和视频资料的本地知识库问答系统。后端基于 FastAPI，前端为原生 HTML/CSS/JS；问答采用检索增强生成（RAG），回答只依据本地知识库，并附带可点击的来源引用。

## 主要功能

- **混合检索**：BM25 + 向量检索（Chroma，`text-embedding-v4`，1024 维），按 RRF 加权融合，支持多查询召回与按文档去重；RRF 后再用 `qwen3-rerank` 重排，取最相关的 5 条进入上下文。
- **多轮对话**：根据历史把当前问题改写为 1-3 个独立检索查询，并自动裁剪历史长度。
- **意图路由与安全**：LLM 前置检查区分 `normal / chitchat / negative / unsafe / injection`，对投诉、越权、注入等问题走固定兜底话术。
- **语义缓存**：常见问题命中后直接返回，省去检索与生成。
- **可控生成**：证据受约束的 Prompt、强制「回复类型 / 回复内容」协议、流式输出、越界引用清洗；资料不足时拒答并提示补充型号或参数。
- **来源溯源**：回答中的 `[n]` 可跳转到对应 PDF 页码或视频时间点。
- **全链路 Trace**：记录每个节点的输入输出、耗时、Token、首字时间，可从前端回看，也可落盘到 `code/traces/`。
- **离线语料流水线**：`loader.py` 解析新闻 / PDF / 视频（ASR、OCR、关键帧描述），`chunk.py` 切块并生成图片与视频片段描述，`retriever.py` 构建向量索引。

## 目录结构

```text
SanyRag/
├── code/                    # 后端与离线流水线
│   ├── app.py               # FastAPI 服务入口（Web 问答 + 文件引用）
│   ├── agent.py             # RAG Agent 编排、流式事件、命令行入口
│   ├── guard.py             # 意图路由与语义缓存
│   ├── recall.py            # 知识召回、rerank 重排、上下文与来源组装
│   ├── retriever.py         # Chroma 向量库 + BM25 混合检索
│   ├── generation.py        # 受控流式生成与引用校验
│   ├── reply.py             # 「回复类型 / 回复内容」协议解析
│   ├── serve_api.py         # 阿里云百炼：LLM / 嵌入 / ASR / OCR / VLM
│   ├── loader.py            # 原始语料解析
│   ├── chunk.py             # 文档切块与多模态描述
│   ├── store.py             # Session.json 会话持久化
│   ├── tracer.py            # 请求级 Trace 记录
│   ├── config.py            # 路径、模型与检索参数
│   ├── agent_test.py        # 端到端性能测试
│   ├── requirements.txt     # Python 依赖
│   ├── chroma/              # 预构建向量库（416 条向量）
│   └── traces/              # Trace 落盘目录
├── web/                     # 前端页面（index.html / app.js / style.css）
├── 三一重工/                # 原始语料：产品 PDF、新闻 Markdown、视频索引
└── 参考资料/
    └── parsed_docs.json     # 解析后的统一文档（49 篇）
```

## 技术栈

| 模块          | 方案                                                                          |
| ------------- | ----------------------------------------------------------------------------- |
| Web 服务      | FastAPI + Uvicorn                                                             |
| 检索          | Chroma + BM25（jieba 分词）+ RRF 融合，`qwen3-rerank` 重排                    |
| 生成          | 通义千问 `qwen-plus`（流式）                                                  |
| 嵌入 / 多模态 | `text-embedding-v4`、`qwen3-vl-plus`、`qwen-vl-ocr`、`paraformer-realtime-v2` |
| 前端          | 原生 HTML / CSS / JavaScript                                                  |

## 启动前准备

### 1. 环境要求

- Python 3.10 及以上（本项目在 Python 3.13.7 下验证）
- 可访问阿里云百炼（DashScope）的网络环境
- 一个有效的 DashScope API Key

### 2. 配置 API Key

问答、嵌入、意图路由都会调用百炼接口，启动前需设置环境变量 `DASHSCOPE_API_KEY`：

```bash
# Git Bash / WSL / macOS / Linux
export DASHSCOPE_API_KEY="sk-xxxxxxxx"
```

```powershell
# Windows PowerShell
$env:DASHSCOPE_API_KEY="sk-xxxxxxxx"
```

```bat
:: Windows CMD
set DASHSCOPE_API_KEY=sk-xxxxxxxx
```

> 当前终端设置只对本次会话有效。如需长期生效，请在系统环境变量中配置后重新打开终端。

### 3. 安装依赖

```bash
cd code
# 可选：创建虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 4. 数据准备（仓库已内置，通常无需操作）

仓库已包含可直接使用的数据：

- `code/chroma/`：预构建向量库，集合 `sany_week6`，共 **416 条** 1024 维向量。
- `参考资料/parsed_docs.json`：**49 篇** 文档的解析结果（31 篇新闻、12 份产品 PDF、6 个视频）。

启动时不会重新解析或重建索引，**不需要**额外准备数据。

> 说明：6 个视频的原始 `.mp4` 文件由于太大未包含在仓库中（仅有转写与片段描述）。问答本身不受影响；如果回答引用了视频片段，前端播放链接会因本地文件缺失而返回 404。产品 PDF 和新闻文件均已包含。

## 如何启动

### 启动 Web 服务

```bash
cd code
python app.py
```

启动后在浏览器打开：

```text
http://127.0.0.1:8000
```

按 `Ctrl + C` 停止服务。

> 检索器采用懒加载：服务启动时不会调用嵌入接口，首次提问时才会初始化向量库并连接百炼。

### 命令行问答

```bash
cd code

# 流式问答（默认）
python agent.py ask "SW936E 电动装载机的整机质量是多少"

# 非流式，附检索来源
python agent.py ask "SY215E 的斗容是多少" --no-stream

# 打印完整 Trace
python agent.py ask "三一重工在风电领域有哪些进展" --trace
```

也可以指定历史消息文件与返回条数：

```bash
python agent.py ask "它的额定载重量呢" --history history.json -k 5
```

其中 `history.json` 为消息列表，例如：

```json
[
  { "role": "user", "content": "SW936E 的整机质量是多少" },
  { "role": "assistant", "content": "11600±300kg。" }
]
```

### 重建索引（可选）

仅在更换或新增语料时需要。向量库已内置，日常使用可跳过。

```bash
cd code

# 1. parsed_docs.json → 参考资料/chunks.json
python chunk.py

# 2. chunks.json → code/chroma（会删除旧索引并调用嵌入接口）
python agent.py build --force
```

如需从原始 PDF / 新闻 / 视频重新解析，先运行 `python loader.py`。该步骤依赖 `参考资料/index.json`（素材清单）和原始素材文件，仓库中未包含 `index.json`，因此完整重建需要自行准备该清单；视频解析还需要 `DASHSCOPE_API_KEY`。

### 运行端到端测试

```bash
cd code
python agent_test.py
```

测试会执行 10 条覆盖单轮/多轮、长短问题、正常/闲聊/负面/注入/不安全等场景的用例，报告输出到 `code/test_report/`。

## HTTP 接口

| 方法   | 路径                    | 说明                                                              |
| ------ | ----------------------- | ----------------------------------------------------------------- |
| GET    | `/`                     | 返回前端页面                                                      |
| POST   | `/api/ask`              | 非流式问答，返回回答与来源                                        |
| POST   | `/api/ask/stream`       | 流式问答，返回 NDJSON 事件（`meta` / `delta` / `done` / `error`） |
| GET    | `/api/chat`             | 读取 `web/Session.json` 中保存的对话                              |
| DELETE | `/api/chat`             | 清空本地对话                                                      |
| GET    | `/api/trace/{trace_id}` | 查看单次请求的完整 Trace                                          |
| GET    | `/api/file/{doc_id}`    | 返回引用对应的本地 PDF / 视频                                     |

请求示例：

```bash
curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"SW936E 的整机质量是多少","k":5,"history":[]}'
```

## 常用配置

主要参数集中在 [code/config.py](code/config.py)：

| 参数              | 默认值              | 说明                                   |
| ----------------- | ------------------- | -------------------------------------- |
| `CHAT_MODEL`      | `qwen-plus`         | 意图路由、查询改写、回答生成使用的模型 |
| `EMBED_MODEL`     | `text-embedding-v4` | 向量嵌入模型                           |
| `COLLECTION`      | `sany_week6`        | Chroma 集合名                          |
| `TOP_K`           | `10`                | 默认返回条数                           |
| `CANDIDATE_K`     | `20`                | 单路召回候选条数                       |
| `WEIGHTS`         | `(0.5, 0.5)`        | BM25 / 向量融合权重                    |
| `RERANK_ENABLED`  | `True`              | 是否启用 `qwen3-rerank` 重排           |
| `RERANK_MODEL`    | `qwen3-rerank`      | 百炼托管的重排模型                     |
| `RERANK_CANDIDATES` | `10`              | 送入 rerank 的 RRF 候选条数            |
| `RERANK_TOP_N`    | `5`                 | rerank 后保留条数                      |
| `CACHE_THRESHOLD` | `0.95`              | 语义缓存命中阈值                       |
| `CHROMA_DIR`      | `code/chroma`       | 本地向量库路径                         |
