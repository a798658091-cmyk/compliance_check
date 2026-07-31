"""
向量化与存储模块

使用 BGE-m3 将 LawChunk 编码为向量，存入 ChromaDB。
- 文档侧（法条原文）：直接编码，不加 instruction prefix
- 查询侧（合同条款）：添加 BGE instruction prefix，优化非对称检索
- 增量存储：按 chunk_id 做 upsert，不重复写入
"""

# ⚠️ 必须在任何 huggingface_hub import 之前设置
import os as _os
_os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import json
import logging
import os
from pathlib import Path
from typing import List, Dict, Optional

from chromadb import PersistentClient
from huggingface_hub import snapshot_download

try:
    from .law_chunker import LawChunk, LawChunker
except ImportError:
    from law_chunker import LawChunk, LawChunker  # 直接运行时使用绝对导入

logger = logging.getLogger(__name__)

# BGE-m3 推荐的中文查询 instruction prefix
# 来源: https://huggingface.co/BAAI/bge-m3
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


class LawEmbedder:
    """
    法律条文向量化与检索

    用法:
        embedder = LawEmbedder(chroma_path="data/chroma_db")
        embedder.embed_and_store(chunks)                     # 增量入库
        results = embedder.search("合同条款内容...", top_k=10)  # 检索相关法条
    """

    def __init__(
        self,
        chroma_path: str = "data/chroma_db",
        collection_name: str = "law_articles",
        model_name: str = "BAAI/bge-m3",
        device: str = "cuda",
        use_fp16: bool = True,
    ):
        """
        Args:
            chroma_path:     ChromaDB 持久化目录
            collection_name: collection 名称
            model_name:      HuggingFace 模型标识
            device:          推理设备 "cuda" | "cpu"
            use_fp16:        是否使用半精度（节省显存）
        """
        self.chroma_path = chroma_path
        self.collection_name = collection_name
        self.model_name = model_name
        self._device = device
        self._use_fp16 = use_fp16

        # 懒加载：首次使用时才加载模型和 collection
        self._model = None
        self._client = None
        self._collection = None

    # ─── 懒加载属性 ──────────────────────────────────────

    @property
    def client(self) -> PersistentClient:
        """懒加载 ChromaDB 客户端"""
        if self._client is None:
            self._client = PersistentClient(path=self.chroma_path)
        return self._client

    @property
    def model(self):
        """懒加载 BGE-m3 模型"""
        if self._model is None:
            logger.info("加载模型: %s", self.model_name)

            # 优先本地缓存（模型已在首次运行时下载好）
            try:
                model_path = snapshot_download(
                    self.model_name,
                    ignore_patterns=["*.DS_Store", "imgs/*"],
                    local_files_only=True,
                )
            except Exception:
                logger.info("本地缓存不完整，尝试在线下载…")
                model_path = snapshot_download(
                    self.model_name,
                    ignore_patterns=["*.DS_Store", "imgs/*"],
                    resume_download=True,
                )

            logger.info(
                "加载嵌入模型: %s (device=%s, fp16=%s)",
                self.model_name, self._device, self._use_fp16,
            )
            from FlagEmbedding import BGEM3FlagModel

            self._model = BGEM3FlagModel(
                model_path,
                use_fp16=self._use_fp16,
                device=self._device,
            )
        return self._model

    @property
    def collection(self):
        """懒加载/创建 ChromaDB collection（仅用于写入）"""
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            try:
                cnt = self._collection.count()
            except Exception:
                cnt = 0
            logger.info(
                "ChromaDB collection '%s': %d 条现有记录",
                self.collection_name, cnt,
            )
        return self._collection

    # ─── numpy 向量缓存（绕过 ChromaDB HNSW bug）─────────

    @property
    def _vector_cache(self):
        """
        懒加载：从本地 .npy + .json 读取向量和文本。

        完全不依赖 ChromaDB 的读取接口，绕过 Windows 上 HNSW bug。
        """
        if self.__dict__.get("_cached_embeddings") is not None:
            return self.__dict__["_cached_embeddings"]

        import numpy as np

        npy_path = Path(self.chroma_path) / "embeddings.npy"
        docs_path = Path(self.chroma_path) / "documents.json"

        if not npy_path.exists() or not docs_path.exists():
            logger.warning("embeddings.npy 或 documents.json 不存在，请先运行 embedder.py 入库")
            cache = {"ids": [], "embeddings": np.empty((0, 1024), dtype=np.float32),
                     "documents": [], "metadatas": []}
            self.__dict__["_cached_embeddings"] = cache
            return cache

        embeddings = np.load(npy_path)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings = embeddings / norms

        docs = json.loads(docs_path.read_text("utf-8"))
        ids = [d["id"] for d in docs]
        documents = [d["text"] for d in docs]
        metadatas = [d["metadata"] for d in docs]

        cache = {
            "ids": ids,
            "embeddings": embeddings,
            "documents": documents,
            "metadatas": metadatas,
        }
        self.__dict__["_cached_embeddings"] = cache
        logger.info("向量缓存就绪: %d 条, shape=%s", len(ids), embeddings.shape)
        return cache

    # ─── 向量化 ──────────────────────────────────────────

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        文档侧向量化：法条文本 → 密集向量。

        不加 instruction prefix，保持法条原文语义。
        BGE-m3 encode 返回 dict，取 dense_vecs。
        """
        if not texts:
            return []

        output = self.model.encode(
            texts,
            batch_size=32,
            max_length=8192,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        return output["dense_vecs"].tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        查询侧向量化：合同条款/待审查文本 → 密集向量。

        添加 BGE instruction prefix，将「待审查条款」
        映射到与「法条原文」相同的向量空间中靠近相关法条的位置。
        """
        return self.embed_queries([query])[0]

    def embed_queries(self, queries: List[str]) -> List[List[float]]:
        """
        批量查询侧向量化。

        将所有查询句子打包成一次 batch 调用 BGE-m3，
        避免逐条调用的开销。
        """
        if not queries:
            return []
        output = self.model.encode(
            [QUERY_INSTRUCTION + q for q in queries],
            batch_size=32,
            max_length=8192,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        return output["dense_vecs"].tolist()

    # ─── 增量存储 ────────────────────────────────────────

    def embed_and_store(self, chunks: List[LawChunk]) -> int:
        """
        批量向量化并增量存入 ChromaDB。

        按 chunk_id 做 upsert：相同 ID 覆盖更新，新 ID 追加写入。
        这意味着同一法条重新处理后不会产生重复记录。

        Args:
            chunks: LawChunk 列表

        Returns:
            实际 upsert 的记录数
        """
        if not chunks:
            logger.info("没有 chunk 需要入库")
            return 0

        import numpy as np
        import json

        texts = [chunk.text for chunk in chunks]
        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        logger.info("正在向量化 %d 条法条…", len(texts))
        embeddings = self.embed_documents(texts)

        # ChromaDB 存 text+metadata+embeddings（embeddings 必须传，
        # 否则 ChromaDB 会自动触发 ONNX embedding 下载）
        logger.info("写入 ChromaDB (upsert %d 条)…", len(ids))
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        # embeddings + text + metadata 独立存本地（绕过 ChromaDB HNSW bug）
        npy_path = Path(self.chroma_path) / "embeddings.npy"
        docs_path = Path(self.chroma_path) / "documents.json"
        emb_array = np.array(embeddings, dtype=np.float32)

        # 合并已有的和新写入的（按 id 去重）
        if npy_path.exists():
            old_emb = np.load(npy_path)
            old_docs = json.loads(docs_path.read_text("utf-8"))
            old_ids = [d["id"] for d in old_docs]
            all_docs = list(old_docs)
            all_embs = [old_emb]
            new_indices = []
            for i, cid in enumerate(ids):
                if cid in old_ids:
                    idx = old_ids.index(cid)
                    all_embs[0][idx] = emb_array[i]
                    all_docs[idx] = {"id": cid, "text": texts[i], "metadata": metadatas[i]}
                else:
                    all_docs.append({"id": cid, "text": texts[i], "metadata": metadatas[i]})
                    new_indices.append(i)
            if new_indices:
                all_embs.append(emb_array[new_indices])
            final_emb = np.concatenate(all_embs, axis=0)
        else:
            all_docs = [{"id": cid, "text": t, "metadata": m}
                        for cid, t, m in zip(ids, texts, metadatas)]
            final_emb = emb_array

        np.save(npy_path, final_emb)
        docs_path.write_text(json.dumps(all_docs, ensure_ascii=False), "utf-8")

        logger.info("✅ 入库完成: %d 条 → embeddings.npy + documents.json", len(ids))
        self.__dict__.pop("_cached_embeddings", None)
        return len(ids)

    # ─── 检索 ────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 10,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        """单条检索（委托给 batch_search）"""
        results = self.batch_search([query], top_k=top_k, where=where)
        return results[0] if results else []

    def batch_search(
        self,
        queries: List[str],
        top_k: int = 10,
        where: Optional[Dict] = None,
    ) -> List[List[Dict]]:
        """
        批量检索：numpy 余弦相似度（绕过 ChromaDB HNSW bug）。

        一次 batch embedding + 一次矩阵乘法 = 所有查询 × 所有文档的
        余弦相似度，然后逐条取 top_k。
        """
        import numpy as np

        if not queries:
            return []

        # 一次 batch embedding
        q_vecs = np.array(self.embed_queries(queries), dtype=np.float32)
        # L2 归一化
        q_norms = np.linalg.norm(q_vecs, axis=1, keepdims=True)
        q_norms[q_norms == 0] = 1.0
        q_vecs = q_vecs / q_norms

        # 文档向量（已归一化）
        cache = self._vector_cache
        doc_vecs = cache["embeddings"]  # N × 1024

        # 余弦相似度 = q_vecs @ doc_vecs.T → M × N
        # 距离 = 1 - 相似度
        sim = q_vecs @ doc_vecs.T
        distances = 1.0 - sim  # M × N

        # metadata 过滤
        if where:
            mask = self._build_filter_mask(cache, where)
            distances[:, ~mask] = 1e9  # 不匹配的文档置为最大距离

        # 逐条取 top_k
        top_k_actual = min(top_k, distances.shape[1])
        top_indices = np.argpartition(distances, top_k_actual, axis=1)[:, :top_k_actual]
        # 对选出的 top_k 再排序
        batch_size = distances.shape[0]
        all_hits: List[List[Dict]] = []

        for i in range(batch_size):
            idxs = top_indices[i]
            # 按距离升序排列
            sorted_order = np.argsort(distances[i][idxs])
            idxs = idxs[sorted_order]

            hits: List[Dict] = []
            for j in idxs:
                hits.append({
                    "chunk_id": cache["ids"][j],
                    "text": cache["documents"][j],
                    "metadata": cache["metadatas"][j],
                    "distance": float(distances[i][j]),
                })
            all_hits.append(hits)

        return all_hits

    @staticmethod
    def _build_filter_mask(cache: dict, where: dict):
        """构建 metadata 过滤 mask"""
        import numpy as np
        n = len(cache["ids"])
        mask = np.ones(n, dtype=bool)
        for key, value in where.items():
            col = np.array([
                m.get(key, "") == value for m in cache["metadatas"]
            ])
            mask = mask & col
        return mask

    # ─── 管理接口 ────────────────────────────────────────

    def get_stats(self) -> Dict:
        """获取向量库统计信息（从本地文件读取，绕过 ChromaDB HNSW bug）"""
        docs_path = Path(self.chroma_path) / "documents.json"
        cnt = 0
        if docs_path.exists():
            cnt = len(json.loads(docs_path.read_text("utf-8")))
        return {
            "collection_name": self.collection_name,
            "total_chunks": cnt,
            "chroma_path": self.chroma_path,
            "model": self.model_name,
        }

    def delete_collection(self) -> None:
        """删除整个 collection（用于重建）"""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = None
        self.__dict__.pop("_cached_embeddings", None)
        logger.info("已删除 collection: %s", self.collection_name)

    def delete_by_source(self, source_filename: str) -> int:
        """
        按源文件删除对应的所有 chunk。

        Args:
            source_filename: 法律 JSON 文件名

        Returns:
            删除的记录数
        """
        before = self.collection.count()
        self.collection.delete(where={"source_file": source_filename})
        after = self.collection.count()
        deleted = before - after
        logger.info(
            "删除 '%s' 的 chunk: %d 条 (剩余 %d)",
            source_filename, deleted, after,
        )
        return deleted


# ══════════════════════════════════════════════════════════
# 命令行入口：python embedder.py [--rebuild]
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys
    import time
    from pathlib import Path

    # 配置日志（直接运行时才启用，作为库时不抢占）
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # 确定路径：脚本在 backend/ingestion/ 下，数据在 ../../data/
    script_dir = Path(__file__).resolve().parent  # ingestion/
    backend_dir = script_dir.parent                # backend/
    project_dir = backend_dir.parent               # compliance_check/

    DATA_DIR = project_dir / "data"
    LAWS_DIR = DATA_DIR / "laws"
    CHROMA_DIR = DATA_DIR / "chroma_db"
    TRACKED_FILE = DATA_DIR / "tracked_files.json"

    rebuild = "--rebuild" in sys.argv

    print("=" * 60)
    print("  法律条文向量化入库")
    print("=" * 60)
    print(f"  法律目录:   {LAWS_DIR}")
    print(f"  向量库:     {CHROMA_DIR}")
    print(f"  增量追踪:   {TRACKED_FILE}")
    print(f"  模式:       {'🔁 全量重建' if rebuild else '📌 增量更新'}")
    print("=" * 60)
    print()

    # ── 步骤 1: 分块 ──────────────────────────────────
    print("[1/2] 读取法律文件并分块...")
    chunker = LawChunker(
        laws_dir=str(LAWS_DIR),
        tracked_path=str(TRACKED_FILE),
    )

    if rebuild:
        # 删除追踪记录，强制全量重新处理
        if TRACKED_FILE.exists():
            TRACKED_FILE.unlink()
        chunker._tracked = {}
        print("  已清除追踪记录，将全量重新处理")

    chunks = chunker.process_all()

    if not chunks:
        print("  没有新的法律文件需要处理，跳过向量化步骤")
        print()
        # 显示当前库状态
        embedder = LawEmbedder(chroma_path=str(CHROMA_DIR))
        stats = embedder.get_stats()
        print(f"  当前向量库: {stats['total_chunks']} 条法条")
        print("=" * 60)
        sys.exit(0)

    print(f"  生成 {len(chunks)} 个 chunk")
    # 打印前几个 chunk 预览
    preview_count = min(3, len(chunks))
    print(f"\n  预览前 {preview_count} 个 chunk:")
    for i, chunk in enumerate(chunks[:preview_count]):
        text_preview = chunk.text[:100] + "..." if len(chunk.text) > 100 else chunk.text
        print(f"  [{chunk.metadata.get('article_no', '?')}] {text_preview}")
    print()

    # ── 步骤 2: 向量化 + 入库 ─────────────────────────
    t0 = time.time()
    print(f"[2/2] 向量化并写入 ChromaDB ({len(chunks)} 条)...")
    print(f"  模型: BAAI/bge-m3 (首次运行需下载模型，约 2.2GB)")

    embedder = LawEmbedder(chroma_path=str(CHROMA_DIR))

    if rebuild:
        embedder.delete_collection()
        print("  已清空旧向量库")

    count = embedder.embed_and_store(chunks)
    elapsed = time.time() - t0

    # ── 汇总 ──────────────────────────────────────────
    print()
    print("=" * 60)
    print(f"  ✅ 完成!")
    print(f"  写入:   {count} 条法条")
    print(f"  耗时:   {elapsed:.1f} 秒")
    if count > 0:
        print(f"  速度:   {count / elapsed:.0f} 条/秒")
    stats = embedder.get_stats()
    print(f"  库总量: {stats['total_chunks']} 条")
    print("=" * 60)