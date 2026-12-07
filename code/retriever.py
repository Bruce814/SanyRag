"""本地 Chroma 索引与 BM25 + 向量混合检索。"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import warnings

try:
    import jieba
except ImportError:
    jieba = None

import chromadb ## ES、Faiss、
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

import config
from chunk import Chunk
import serve_api

warnings.filterwarnings("ignore", message="The class `Chroma` was deprecated.*")
if jieba:
    jieba.setLogLevel(logging.WARNING)


_STOP_WORDS = set("""
的 了 是 在 有 和 与 或 及 就 都 也
很 还 又 如果 我要 我想 想要 可以 什么 怎么
如何 哪些 哪个 这个 那个 一个 请问 帮我 推荐
好的 一下 吗 呢 吧 啊 呀 哦 我 你 他
她 它 我们 你们 他们 的话 需要 有没有 适合
能否 是否
""".split())
_ALNUM_RE = re.compile(r"[a-z0-9]+")
_CJK_RUN_RE = re.compile(r"[一-鿿]+")  # 连续汉字


def _tokenize(text: str) -> list[str]:
    """中文分词并过滤停用词；没装 jieba 时用汉字二元组兜底。"""
    text = str(text).lower()
    if jieba:
        return [token for token in jieba.lcut_for_search(text)
                if token.strip() and token not in _STOP_WORDS
                and any(char.isalnum() for char in token)]
    tokens = _ALNUM_RE.findall(text)
    for run in _CJK_RUN_RE.findall(text):
        tokens.extend([run] if len(run) == 1 else
                      [run[i:i + 2] for i in range(len(run) - 1)])
    return [token for token in tokens if token not in _STOP_WORDS]


def format_location(meta: dict) -> str:
    """返回页码或视频时间。"""
    if "page" in meta:
        return f"p.{meta['page']}"
    if "start" in meta:
        return f"{meta['start']:.1f}-{meta['end']:.1f}s"
    return ""


def format_doc(doc: Document) -> str:
    """把一条结果格式化成可读文本。"""
    meta = doc.metadata
    """ 视频 | 三一重工介绍宣传片 \n 三一重工->宣传片-> 三一重工介绍宣传片 -> 公司成就 -> 在1998xxxx"""

    ## 这里的 Document = 我们说的 Chunk。
    ## 长文档压缩的逻辑一般有2种： Chunk、Compress（主流做：Summary）

    return (f"{meta.get('doc_type', '')} | {meta.get('title', '')} "
            f"{format_location(meta)} | {meta.get('heading', '')}\n"
            f"    {str(meta.get('text') or '')[:500]}")


class ChunkIndex:
    """chunks.json 对应的本地 Chroma 索引。"""

    def __init__(self, collection: str = config.COLLECTION) -> None:
        """绑定集合；chunks.json 只在重建索引时才需要，运行期不读。"""
        self.collection = collection
        self._documents: list[Document] | None = None
        self._db: Chroma | None = None

    @property
    def documents(self) -> list[Document]:
        """懒加载 chunks.json；已有 Chroma 时查询链路不依赖它。"""
        if self._documents is None:
            self._documents = self._load_documents()
        return self._documents

    @property
    def db(self) -> Chroma:
        """懒加载 Chroma 客户端。Database"""
        if self._db is None:
            self._db = Chroma(
                persist_directory=str(config.CHROMA_DIR),
                collection_name=self.collection,
                embedding_function=serve_api.DashScopeEmbeddings())
        return self._db

    def ensure(self, force: bool = False) -> int:
        """已有索引直接复用；只有 force=True 才重建。"""
        count = 0 if force else self.count()
        if count:
            print(f"  复用本地索引：{count} 条向量 → {config.CHROMA_DIR}")
            return count
        return self.build()

    def build(self) -> int:
        """删除旧索引，从 chunks.json 重建并写 manifest。"""
        if not self.documents:
            raise ValueError("chunks.json 没有可索引的 chunk")
        if config.CHROMA_DIR.exists():
            shutil.rmtree(config.CHROMA_DIR)
        config.INDEX_MANIFEST.unlink(missing_ok=True)
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        self._db = Chroma.from_documents(
            self.documents, embedding=serve_api.DashScopeEmbeddings(),
            ids=[doc.metadata["chunk_id"] for doc in self.documents],
            collection_name=self.collection,
            persist_directory=str(config.CHROMA_DIR))
        count = self._db._collection.count()
        self._write_manifest(count)
        return count

    def count(self) -> int:
        """读取集合内的实际向量数。"""
        if not config.CHROMA_DIR.exists():
            return 0
        try:
            client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
            return client.get_collection(self.collection).count()
        except Exception:
            return 0

    def as_retriever(self, k: int = config.CANDIDATE_K):
        """转成 LangChain 向量检索器。"""
        return self.db.as_retriever(search_kwargs={"k": k})

    def all_documents(self) -> list[Document]:
        """读取索引内全部文档，供 BM25 建索引。"""
        data = self.db.get()
        return [Document(page_content=text or "", metadata=meta or {})
                for text, meta in zip(data["documents"] or [],
                                      data["metadatas"] or [])]

    def _write_manifest(self, count: int) -> None:
        """写入索引快照。"""
        manifest = {
            "chunk_count": len(self.documents),
            "chunk_hash": hashlib.sha256(config.CHUNKS.read_bytes()).hexdigest(),
            "collection": self.collection,
            "embedding_model": config.EMBED_MODEL,
            "embedding_dim": config.EMBED_DIM,
            "index_count": count,
        }
        config.INDEX_MANIFEST.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _load_documents() -> list[Document]:
        """从 chunks.json 还原 LangChain Document；运行期查询不会调用。"""
        if not config.CHUNKS.exists():
            raise FileNotFoundError(
                f"缺少 {config.CHUNKS}：现有 Chroma 可直接查询；"
                "只有在重建索引（build --force）时才需要 chunks.json")
        items = json.loads(config.CHUNKS.read_text(encoding="utf-8"))
        return [Chunk.from_dict(item).to_document() for item in items]


class HybridRetriever:
    """ BM25 Retriever + ChunkIndex """
    """BM25 + 向量双路召回，单 query 融合、多 query 加权 RRF。"""

    def __init__(self, collection: str = config.COLLECTION) -> None:
        """确保索引可用并装配检索器。"""
        self.index = ChunkIndex(collection)
        self.index.ensure()
        self._build_retrievers()

    def retrieve(self, queries: str | list[str],
                 k: int = config.TOP_K) -> list[Document]:
        """检索入口：返回按文档去重后的 top-k。"""
        queries = self._normalize_queries(queries)
        per_query_k = config.CANDIDATE_K if len(queries) == 1 else config.PER_QUERY_K
        candidates = [self._search(query, per_query_k) for query in queries]

        if len(candidates) == 1:
            return self._limit_per_document(candidates[0], k)
        documents, protected = self._weighted_rrf(candidates)
        return self._limit_per_document(documents, k, protected)

    def _build_retrievers(self) -> None:
        """按索引内容构建 BM25 和向量两路检索器。"""
        documents = self.index.all_documents()
        self.bm25 = (BM25Retriever.from_documents(
            documents, preprocess_func=_tokenize) if documents else None)
        if self.bm25:
            self.bm25.k = config.CANDIDATE_K
        self.vector = self.index.as_retriever(config.CANDIDATE_K)

    def _search(self, query: str, limit: int) -> list[Document]:
        """单 query：BM25 和向量分别召回，再用加权 RRF 融合。"""
        bm25_docs = self.bm25.invoke(query) if self.bm25 else []
        vector_docs = self.vector.invoke(query)
        return self._fuse_rrf([bm25_docs, vector_docs],
                              list(config.WEIGHTS))[:limit]

    def _fuse_rrf(self, ranked_lists: list[list[Document]],
                  weights: list[float]) -> list[Document]:
        """按 score = Σ weight / (RRF_K + rank) 融合多路结果。"""
        if len(ranked_lists) != len(weights):
            raise ValueError("ranked_lists 与 weights 数量不一致")
        scores: dict[str, float] = {}
        documents: dict[str, Document] = {}
        for ranked, weight in zip(ranked_lists, weights):
            for rank, doc in enumerate(ranked, 1):
                chunk_id = self._chunk_id(doc)
                documents[chunk_id] = doc
                scores[chunk_id] = scores.get(chunk_id, 0.0) + (
                    weight / (config.RRF_K + rank))
        ordered = sorted(scores, key=lambda chunk_id: scores[chunk_id],
                         reverse=True)
        return [documents[chunk_id] for chunk_id in ordered]

    def _weighted_rrf(
            self, per_query: list[list[Document]]
    ) -> tuple[list[Document], set[str]]:
        """多 query 加权 RRF，并保护每路 Top1。"""
        weights = [config.QUERY_WEIGHTS[
            min(index, len(config.QUERY_WEIGHTS) - 1)]
            for index in range(len(per_query))]
        fused = self._fuse_rrf(per_query, weights)
        top1: list[Document] = []
        protected: set[str] = set()
        for results in per_query:
            if not results:
                continue
            chunk_id = self._chunk_id(results[0])
            if chunk_id not in protected:
                top1.append(results[0])
                protected.add(chunk_id)

        rest = [doc for doc in fused if self._chunk_id(doc) not in protected]
        return (top1 + rest)[:config.CANDIDATE_K], protected

    def _limit_per_document(self, documents: list[Document], k: int,
                            protected: set[str] | None = None) -> list[Document]:
        """优先保留 Top1，再按 doc_id 去重，最后用剩余 chunk 补足。"""
        if k <= 0:
            return []
        protected = set(protected or ())
        selected: list[Document] = []
        seen_docs: set[str] = set()
        seen_chunks: set[str] = set()

        for doc in documents:
            chunk_id = self._chunk_id(doc)
            if chunk_id in protected and chunk_id not in seen_chunks:
                selected.append(doc)
                seen_chunks.add(chunk_id)
                seen_docs.add(str(doc.metadata.get("doc_id") or chunk_id))
                if len(selected) == k:
                    return selected

        for doc in documents:
            doc_id = str(doc.metadata.get("doc_id") or self._chunk_id(doc))
            if doc_id in seen_docs:
                continue
            selected.append(doc)
            seen_docs.add(doc_id)
            seen_chunks.add(self._chunk_id(doc))
            if len(selected) == k:
                return selected

        for doc in documents:
            chunk_id = self._chunk_id(doc)
            if chunk_id not in seen_chunks:
                selected.append(doc)
                seen_chunks.add(chunk_id)
                if len(selected) == k:
                    break
        return selected

    @staticmethod
    def _normalize_queries(queries: str | list[str]) -> list[str]:
        """去重、去空并限制 query 数量。"""
        items = [queries] if isinstance(queries, str) else queries
        result = []
        for query in items:
            query = str(query).strip()
            if query and query not in result:
                result.append(query)
        if not result:
            raise ValueError("至少需要一个检索 query")
        return result[:config.MAX_QUERIES]

    @staticmethod
    def _chunk_id(doc: Document) -> str:
        """返回文档的 chunk_id。"""
        return str(doc.metadata.get("chunk_id") or doc.id or "")


def main() -> None:
    """命令行入口：建索引或查询。"""
    parser = argparse.ArgumentParser(description="Week6 混合检索")
    parser.add_argument("query", nargs="?", default="三一重工 风电 装机")
    parser.add_argument("-k", type=int, default=config.TOP_K)
    parser.add_argument("--build", action="store_true", help="确保索引存在")
    parser.add_argument("--force", action="store_true", help="强制重建索引")
    args = parser.parse_args()

    if args.build or args.force:
        count = ChunkIndex().ensure(force=args.force)
        print(f"  {count} 条向量 → {config.CHROMA_DIR}")
        return

    engine = HybridRetriever()
    print(f"Q: {args.query}\n")
    for rank, doc in enumerate(engine.retrieve(args.query, args.k), 1):
        print(f"[{rank}] {format_doc(doc)}\n")


if __name__ == "__main__":
    main()
