"""
法条检索 Agent：批量双路召回 + RRF 融合。

管道位置:
  decomposer (List[DecomposedPoint])
       │
       ▼
  retriever_agent (legal_query × N → 批量检索 → 相关法条)
       │
       ▼
  risk_agent (合同条款 + 检索到的法条 → 风险判断)

核心设计:
  1. 批量 embedding — 所有 legal_query 打包一次调 BGE-m3
  2. 批量检索 — numpy 余弦相似度（绕过 ChromaDB HNSW bug）
  3. 双路召回 — 向量（语义）+ BM25（关键词），RRF 融合
     - 语义路: BGE-m3 → numpy cosine
     - 关键词路: jieba 分词 + rank_bm25
"""

from __future__ import annotations

# ⚠️ 必须在任何 huggingface_hub / FlagEmbedding import 之前设置
import os as _os
_os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import jieba
from rank_bm25 import BM25Okapi

try:
    from .decomposer import DecomposedPoint
except ImportError:
    from decomposer import DecomposedPoint

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# 通则兜底检索（第三编"合同"·第一分编"通则"，第463-594条）
# ══════════════════════════════════════════════════════════
#
# 违约金、定金/保证金、解除权、免责、不可抗力、格式条款等高频审查点，
# 依据都在这个分编里。但这些条文字面上和"融资租赁合同""保管合同"
# "保证合同"等专章条文重叠度低，在全库粗排里经常被专章条文的表面
# 相似词挤出候选池（例如"承租人""出租人""违约金"同时出现在融资租赁
# 章节，向量距离反而更近）。
#
# 因此单独对这个分编做一次不受专章噪声干扰的兜底检索，与全库粗排结果
# 合并后再进入精排，而不是依赖 concept_tag 字符串去匹配——concept_tag
# 是 LLM 生成的自由文本，用它做规则匹配不可靠。
BACKBONE_WHERE = {
    "part_title": "第三编　合同",
    "subpart_title": "第一分编　通则",
}

# 通则兜底扫描的第二个范围：第一编总则（基本原则 + 民事法律行为效力规则）。
# 用途限制/租金递增/送达生效等条款常常不涉及合同专章规则，而是要靠"意思表示
# 生效"（第137条）、"法律行为有效要件/无效情形"（第143/153条）、"自愿/公平/
# 诚信原则"（第5-7条）这类总则性条款判断——这些条文全库粗排时几乎不会被
# 召回（词面和专章条文差异太大），必须单独兜底扫描后交给精排判断真实相关性。
GENERAL_PROVISIONS_WHERE = {
    "part_title": "第一编　总则",
}


# ══════════════════════════════════════════════════════════
# 中文分词
# ══════════════════════════════════════════════════════════

def tokenize(text: str) -> List[str]:
    """jieba 精确模式分词"""
    tokens = jieba.lcut(text)
    return [t.strip() for t in tokens if t.strip()]


# ══════════════════════════════════════════════════════════
# BM25 封装
# ══════════════════════════════════════════════════════════

class BM25Index:
    """rank_bm25 的薄封装"""

    def __init__(self):
        self._bm25: Optional[BM25Okapi] = None
        self._docs: List[Tuple[str, str, Dict]] = []  # [(chunk_id, text, metadata)]

    def index(self, documents: List[Tuple[str, str, Dict]]) -> None:
        self._docs = documents
        tokenized = [tokenize(text) for _, text, _ in documents]
        self._bm25 = BM25Okapi(tokenized)
        logger.info("BM25 索引: %d 篇文档", len(documents))

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        return self.batch_search([query], top_k)[0]

    def batch_search(self, queries: List[str], top_k: int = 10) -> List[List[Dict]]:
        if self._bm25 is None or not self._docs:
            return [[] for _ in queries]

        all_results: List[List[Dict]] = []
        for q in queries:
            tokens = tokenize(q)
            scores = self._bm25.get_scores(tokens)
            # 取 top_k
            indexed = [(i, s) for i, s in enumerate(scores) if s > 0]
            indexed.sort(key=lambda x: x[1], reverse=True)
            top = indexed[:top_k]

            results: List[Dict] = []
            for doc_idx, bm25_score in top:
                chunk_id, text, metadata = self._docs[doc_idx]
                results.append({
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": metadata,
                    "bm25_score": float(bm25_score),
                })
            all_results.append(results)

        return all_results


# ══════════════════════════════════════════════════════════
# RRF 融合
# ══════════════════════════════════════════════════════════

def rrf_fusion(
    vector_hits: List[Dict],
    bm25_hits: List[Dict],
    k: int = 60,
    top_k: int = 10,
) -> List[Dict]:
    """
    Reciprocal Rank Fusion。

    RRF_score(d) = Σ 1/(k + rank_i(d))
    """
    scores: Dict[str, float] = {}
    docs: Dict[str, Dict] = {}

    for rank, hit in enumerate(vector_hits):
        cid = hit["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
        docs[cid] = hit

    for rank, hit in enumerate(bm25_hits):
        cid = hit["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
        if cid not in docs:
            docs[cid] = hit

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    fused: List[Dict] = []
    for cid, rrf_score in ranked[:top_k]:
        doc = dict(docs[cid])
        doc["rrf_score"] = rrf_score
        fused.append(doc)

    return fused


# ══════════════════════════════════════════════════════════
# Reranker（精排）
# ══════════════════════════════════════════════════════════

class RerankerStage:
    """
    bge-reranker-v2-m3 精排 + Score Gap 自适应截断。

    粗排召回较多候选 → reranker 逐对打分 → 按分数下降趋势截断。
    不同查询的分数分布不同，用 gap 检测比固定阈值更鲁棒。

    例如: [0.95, 0.93, 0.91, 0.90, 0.89, 0.71, 0.70]
                           最大gap在这里 ↑ (0.89→0.71)
    保留前5个。
    """

    # 通则/总则兜底候选保底：即使被 score-gap 断崖挡在截断线外，只要
    # 绝对分数超过这个低门槛，说明 reranker 并未判定为完全不相关，
    # 仍单独带回最多 FALLBACK_MAX_EXTRA 条——避免专章条文分数虚高，
    # 把真正该兜底的通则/总则条款挤没。
    FALLBACK_MIN_SCORE = 0.03
    FALLBACK_MAX_EXTRA = 5

    # reviewer 兜底用的"宽检索"：跳过 score-gap 断崖截断，只按绝对分数
    # 过滤 + 硬上限截断。用于 risk_agent 判定 INSUFFICIENT_EVIDENCE 后，
    # reviewer 怀疑是截断过严而不是库里真没有，重新放宽看看。
    WIDE_MIN_SCORE = 0.02
    WIDE_MAX_K = 15

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        min_k: int = 3,
        use_fp16: bool = True,
    ):
        self.model_name = model_name
        self.min_k = min_k
        self.use_fp16 = use_fp16
        self._model = None

    @property
    def model(self):
        """懒加载 reranker 模型"""
        if self._model is None:
            from huggingface_hub import snapshot_download
            from FlagEmbedding import FlagReranker

            logger.info("加载 reranker: %s (hf-mirror)", self.model_name)

            # 先尝试本地缓存
            try:
                model_path = snapshot_download(
                    self.model_name,
                    ignore_patterns=["*.DS_Store", "imgs/*"],
                    local_files_only=True,
                )
                logger.info("reranker 使用缓存: %s", model_path)
            except Exception:
                # 本地没有 → 在线下载（走 hf-mirror）
                logger.info("本地无缓存，从 hf-mirror 下载（约 2GB，仅首次）…")
                try:
                    model_path = snapshot_download(
                        self.model_name,
                        ignore_patterns=["*.DS_Store", "imgs/*"],
                        resume_download=True,
                    )
                except Exception as e2:
                    logger.error("hf-mirror 下载失败: %s", e2)
                    raise RuntimeError(
                        f"reranker 模型下载失败。请检查网络，或手动下载后放置到 "
                        f"HuggingFace 缓存目录。模型: {self.model_name}"
                    ) from e2

            self._model = FlagReranker(model_path, use_fp16=self.use_fp16)
        return self._model

    def rerank(
        self, query: str, candidates: List[Dict], normalize: bool = True,
    ) -> List[Dict]:
        """单条精排"""
        result = self.batch_rerank([query], [candidates], normalize)
        return result[0]

    def batch_rerank(
        self,
        queries: List[str],
        candidates_list: List[List[Dict]],
        normalize: bool = True,
        wide: bool = False,
    ) -> List[List[Dict]]:
        """
        批量精排 + 截断。

        wide=True 时跳过 score-gap 断崖截断，改用宽松的绝对分数过滤
        （WIDE_MIN_SCORE）+ 硬上限（WIDE_MAX_K），供 reviewer 的兜底
        重检索使用——怀疑 risk_agent 判定 INSUFFICIENT_EVIDENCE 是
        因为正常截断过严丢的，而不是库里真没有相关法条。
        """
        if not queries or not any(candidates_list):
            return [[] for _ in queries]

        # 构建所有 (query, doc) 对
        pairs: List[List[str]] = []
        pair_map: List[Tuple[int, int, str]] = []
        for qi, candidates in enumerate(candidates_list):
            for di, c in enumerate(candidates):
                pairs.append([queries[qi], c["text"]])
                pair_map.append((qi, di, c["chunk_id"]))

        # 一次 batch 推理
        scores = self.model.compute_score(pairs, normalize=normalize)
        if isinstance(scores, float):
            scores = [scores]

        # 按 query 分组 + 截断
        results: List[List[Dict]] = [[] for _ in queries]
        for (qi, di, cid), score in zip(pair_map, scores):
            candidates_list[qi][di]["rerank_score"] = float(score)

        for qi, candidates in enumerate(candidates_list):
            ranked = sorted(
                candidates, key=lambda c: c.get("rerank_score", 0), reverse=True,
            )
            if wide:
                results[qi] = [
                    c for c in ranked
                    if c.get("rerank_score", 0) >= self.WIDE_MIN_SCORE
                ][:self.WIDE_MAX_K]
            else:
                results[qi] = self._score_gap_cutoff(ranked)

        return results

    def _score_gap_cutoff(self, ranked: List[Dict]) -> List[Dict]:
        """
        Score Gap 自适应截断 + 兜底候选保底通道。

        从头扫描，找第一个相对下降 ≥ 30% 的断崖。
        结果数约束在 [min_k, max_k] 之间。

        断崖截断只在"普通候选"（粗排+RRF 命中）之间比较，不含兜底候选
        （只在通则/总则兜底检索里出现），因为兜底候选和专章条文本就不是
        同一类问题的竞争者，分数量级天然偏低，用同一套断崖规则会把它们
        整体挤没。断崖截断后，被挡在外面的兜底候选只要绝对分数超过
        FALLBACK_MIN_SCORE，额外带回最多 FALLBACK_MAX_EXTRA 条。
        """
        main = [c for c in ranked if not c.get("is_fallback")]
        fallback = [c for c in ranked if c.get("is_fallback")]

        scores = [c.get("rerank_score", 0) for c in main]
        n = len(scores)
        max_k = 8

        if n <= self.min_k:
            cutoff_main = main
        else:
            # 从头找第一个显著断崖
            cutoff = min(n, max_k)
            for i in range(min(n - 1, max_k - 1)):
                prev = scores[i]
                curr = scores[i + 1]
                if prev > 0 and (prev - curr) / prev >= 0.3:
                    cutoff = max(i + 1, self.min_k)  # 断崖但不少于 min_k
                    logger.debug(
                        "Score Gap 截断: %.3f→%.3f (%.0f%%) at #%d, 保留 %d",
                        prev, curr, (prev - curr) / prev * 100, i + 1, cutoff,
                    )
                    break
            cutoff_main = main[:cutoff]

        kept_ids = {c["chunk_id"] for c in cutoff_main}
        extra = [
            c for c in fallback
            if c["chunk_id"] not in kept_ids
            and c.get("rerank_score", 0) >= self.FALLBACK_MIN_SCORE
        ][:self.FALLBACK_MAX_EXTRA]

        result = sorted(
            cutoff_main + extra, key=lambda c: c.get("rerank_score", 0), reverse=True,
        )
        return result


# ══════════════════════════════════════════════════════════
# HybridRetriever
# ══════════════════════════════════════════════════════════

@dataclass
class RetrievalResult:
    """单条 legal_query 的检索结果"""
    legal_query: str
    source_clause_id: str
    concept_tag: str
    hits: List[Dict] = field(default_factory=list)
    needs_react: bool = False


class HybridRetriever:
    """
    三阶段混合检索器：粗排 → RRF 融合 → 精排截断。

    用法:
        retriever = HybridRetriever(embedder)
        results = retriever.retrieve_for_points(decomposed_points)
    """

    REACT_DISTANCE_THRESHOLD = 0.5

    def __init__(
        self,
        embedder,
        coarse_k: int = 50,         # 粗排每路召回数
        rrf_k: int = 25,            # RRF 融合后保留数
        rerank_min_k: int = 3,      # 精排保底保留数
        backbone_k: int = 132,      # 合同通则兜底检索召回数（通则分编共132条，全量纳入交给精排筛选）
        general_k: int = 204,       # 总则编兜底检索召回数（总则编共204条，全量纳入交给精排筛选）
    ):
        self.embedder = embedder
        self.coarse_k = coarse_k
        self.rrf_k = rrf_k
        self.rerank_min_k = rerank_min_k
        self.backbone_k = backbone_k
        self.general_k = general_k
        self._bm25: Optional[BM25Index] = None
        self._reranker: Optional[RerankerStage] = None

    @property
    def bm25(self) -> BM25Index:
        if self._bm25 is None:
            logger.info("构建 BM25 索引（jieba + rank_bm25）…")
            cache = self.embedder._vector_cache
            docs = list(zip(cache["ids"], cache["documents"], cache["metadatas"]))
            self._bm25 = BM25Index()
            self._bm25.index(docs)
        return self._bm25

    @property
    def reranker(self) -> RerankerStage:
        if self._reranker is None:
            self._reranker = RerankerStage(
                min_k=self.rerank_min_k,
            )
        return self._reranker

    @property
    def bm25(self) -> BM25Index:
        """懒加载：从 numpy 缓存读取法条文本构建 BM25 索引"""
        if self._bm25 is None:
            logger.info("构建 BM25 索引（jieba + rank_bm25）…")
            cache = self.embedder._vector_cache
            docs = list(zip(
                cache["ids"],
                cache["documents"],
                cache["metadatas"],
            ))
            self._bm25 = BM25Index()
            self._bm25.index(docs)
        return self._bm25

    # ─── 批量检索（三阶段 + 通则兜底）──────────────────

    def batch_retrieve(
        self, queries: List[str],
    ) -> List[List[Dict]]:
        """
        粗排(全库) → RRF融合 → 合并两路兜底候选 → 精排+截断

        兜底1（合同通则）: 违约金/定金/解除权/免责等一般规则集中在"第三编
        合同·第一分编 通则"（第463-594条），但全库粗排中这些条文常被融资
        租赁、保管、保证等专章条文的表面相似词挤出候选池。

        兜底2（总则编）: 用途限制/送达生效/条款效力等问题要靠"意思表示
        生效""法律行为无效情形""自愿/公平/诚信原则"这类总则性条款（第一编
        总则，第1-204条）判断，但这些条文词面上和合同专章差异太大，全库
        粗排几乎不会召回。

        两路都单独做不受专章噪声干扰的检索，合并去重后一起交给 reranker
        精排判断真实相关性——而不是直接采信，避免把无关条文硬塞进结果。
        """
        if not queries:
            return []

        # 阶段 1: 双路粗排（大 K，多召回）+ 两路兜底
        vector_results = self.embedder.batch_search(queries, top_k=self.coarse_k)
        bm25_results = self.bm25.batch_search(queries, top_k=self.coarse_k)
        backbone_results = self.embedder.batch_search(
            queries, top_k=self.backbone_k, where=BACKBONE_WHERE,
        )
        general_results = self.embedder.batch_search(
            queries, top_k=self.general_k, where=GENERAL_PROVISIONS_WHERE,
        )

        # 阶段 2: RRF 融合 + 合并两路兜底候选（按 chunk_id 去重）
        #
        # 兜底候选打上 is_fallback 标记：粗排+RRF 命中的候选走正常
        # score-gap 截断；只在兜底里出现（没被粗排召回）的候选，交给
        # reranker 打分后单独走保底通道判断是否带回，避免和专章条文
        # 竞争同一个 score-gap 断崖名额。
        fused: List[List[Dict]] = []
        for v_hits, b_hits, bb_hits, gp_hits in zip(
            vector_results, bm25_results, backbone_results, general_results,
        ):
            merged = rrf_fusion(v_hits, b_hits, top_k=self.rrf_k)
            existing_ids = {h["chunk_id"] for h in merged}
            for h in bb_hits + gp_hits:
                if h["chunk_id"] not in existing_ids:
                    h = dict(h)
                    h["is_fallback"] = True
                    merged.append(h)
                    existing_ids.add(h["chunk_id"])
            fused.append(merged)

        # 阶段 3: 精排 + 自适应阈值截断（兜底候选一并参与打分，
        # reranker 判断真不相关会被截断掉，不会强行留在结果里）
        logger.info(
            "精排: %d 条查询 × ~%d 候选（含两路兜底）→ reranker 打分",
            len(queries), self.rrf_k + self.backbone_k + self.general_k,
        )
        results = self.reranker.batch_rerank(queries, fused)

        return results

    # ─── 宽检索（reviewer 兜底用）──────────────────────

    def wide_retrieve(self, legal_query: str, concept_tag: str) -> List[Dict]:
        """
        跳过 score-gap 截断的宽检索，供 reviewer 对 INSUFFICIENT_EVIDENCE
        结果做兜底重检索——怀疑是截断过严丢的，不是库里真没有。

        复用与 retrieve_for_points 相同的召回范围（主库 + 通则/总则兜底），
        只是精排阶段换成绝对分数阈值 + 硬上限，把 risk_agent 可能没看到
        的候选也摆出来。
        """
        queries = [legal_query, concept_tag]
        vector_results = self.embedder.batch_search(queries, top_k=self.coarse_k)
        bm25_results = self.bm25.batch_search(queries, top_k=self.coarse_k)
        backbone_results = self.embedder.batch_search(
            queries, top_k=self.backbone_k, where=BACKBONE_WHERE,
        )
        general_results = self.embedder.batch_search(
            queries, top_k=self.general_k, where=GENERAL_PROVISIONS_WHERE,
        )

        fused: List[List[Dict]] = []
        for v_hits, b_hits, bb_hits, gp_hits in zip(
            vector_results, bm25_results, backbone_results, general_results,
        ):
            merged = rrf_fusion(v_hits, b_hits, top_k=self.rrf_k)
            existing_ids = {h["chunk_id"] for h in merged}
            for h in bb_hits + gp_hits:
                if h["chunk_id"] not in existing_ids:
                    merged.append(h)
                    existing_ids.add(h["chunk_id"])
            fused.append(merged)

        results = self.reranker.batch_rerank(queries, fused, wide=True)

        merged_out: Dict[str, Dict] = {}
        for hits in results:
            for h in hits:
                cid = h["chunk_id"]
                if cid not in merged_out or h.get("rerank_score", 0) > merged_out[cid].get("rerank_score", 0):
                    merged_out[cid] = h

        return sorted(
            merged_out.values(), key=lambda h: h.get("rerank_score", 0), reverse=True,
        )

    # ─── 单条检索 ──────────────────────────────────────

    def retrieve(
        self, query: str, retry: bool = True,
    ) -> Tuple[List[Dict], bool]:
        """单条检索（ReAct 回退用）"""
        results = self.batch_retrieve([query])
        hits = results[0] if results else []

        needs_react = False
        if retry and hits:
            d = hits[0].get("distance")
            if d is not None and d > self.REACT_DISTANCE_THRESHOLD:
                needs_react = True

        return hits, needs_react

    # ─── DecomposedPoint 入口 ──────────────────────────

    def retrieve_for_points(
        self, points: List[DecomposedPoint],
    ) -> List[RetrievalResult]:
        """decomposer 输出 → 多 query 检索 + 合并去重 → RetrievalResult"""
        if not points:
            return []

        # 展平所有 query: [{legal, concept_tag, variants...}, ...]
        #
        # concept_tag 单独作为一条查询：legal_query 通常是复合的自然语言
        # 问题（例如"提前退租需同意且保证金不退是否合法"），reranker 对这类
        # 长句容易被其中一个子概念（"未经同意"）带偏，压过另一个子概念
        # （"保证金"）。concept_tag 短而聚焦（如"保证金"），能让通则分编
        # 里的抽象规则条文（第五百八十六条定金）获得更准确的相关性分数。
        query_groups: List[List[str]] = []
        flat_queries: List[str] = []
        for p in points:
            group = [p.legal_query, p.concept_tag] + list(p.query_variants)
            query_groups.append(group)
            flat_queries.extend(group)

        logger.info(
            "三阶段检索: %d 点 → %d query, 粗排K=%d, RRF_K=%d",
            len(points), len(flat_queries), self.coarse_k, self.rrf_k,
        )

        all_hits = self.batch_retrieve(flat_queries)

        # 按点归组 → 合并去重
        results: List[RetrievalResult] = []
        cursor = 0
        for i, point in enumerate(points):
            group = query_groups[i]
            group_hits = all_hits[cursor:cursor + len(group)]
            cursor += len(group)

            # 按 chunk_id 去重合并，保留最高 rerank_score
            merged: Dict[str, Dict] = {}
            for hits in group_hits:
                for h in hits:
                    cid = h["chunk_id"]
                    if cid not in merged or h.get("rerank_score", 0) > merged[cid].get("rerank_score", 0):
                        merged[cid] = h

            hits = sorted(
                merged.values(),
                key=lambda h: h.get("rerank_score", 0), reverse=True,
            )

            needs_react = False
            if hits:
                d = hits[0].get("distance")
                if d is not None and d > self.REACT_DISTANCE_THRESHOLD:
                    needs_react = True

            results.append(RetrievalResult(
                legal_query=point.legal_query,
                source_clause_id=point.source_clause_id,
                concept_tag=point.concept_tag,
                hits=hits,
                needs_react=needs_react,
            ))

        results.sort(key=lambda r: r.source_clause_id)

        rc = sum(1 for r in results if r.needs_react)
        avg_hits = sum(len(r.hits) for r in results) / max(len(results), 1)
        logger.info(
            "检索完成: %d 条, 平均 %.1f 个结果, %d 需 ReAct",
            len(results), avg_hits, rc,
        )
        return results


def create_hybrid_retriever(embedder) -> HybridRetriever:
    """便捷工厂：使用 config/settings.py 中的检索参数"""
    try:
        from ..config.settings import (
            RETRIEVAL_COARSE_K, RETRIEVAL_RRF_K, RETRIEVAL_BACKBONE_K,
            RETRIEVAL_GENERAL_K, RERANKER_MIN_K,
        )
    except ImportError:
        try:
            from config.settings import (
                RETRIEVAL_COARSE_K, RETRIEVAL_RRF_K,
                RETRIEVAL_BACKBONE_K, RETRIEVAL_GENERAL_K,
                RERANKER_MIN_K,
            )
        except ImportError:
            (
                RETRIEVAL_COARSE_K,
                RETRIEVAL_RRF_K,
                RETRIEVAL_BACKBONE_K,
                RERANKER_MIN_K,
            ) = 50, 25, 20, 3
            RETRIEVAL_GENERAL_K = 204

    return HybridRetriever(
        embedder=embedder,
        coarse_k=RETRIEVAL_COARSE_K,
        rrf_k=RETRIEVAL_RRF_K,
        rerank_min_k=RERANKER_MIN_K,
        backbone_k=RETRIEVAL_BACKBONE_K,
        general_k=RETRIEVAL_GENERAL_K,
    )
