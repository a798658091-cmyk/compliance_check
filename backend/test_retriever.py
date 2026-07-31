"""
测试 retriever_agent — 完整管道 + 分路分数展示

用法:
    cd backend
    python test_retriever.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ingestion.embedder import LawEmbedder
from agents.retriever_agent import (
    HybridRetriever,
    RetrievalResult,
    rrf_fusion,
)


def main():
    data_dir = Path(__file__).resolve().parent.parent / "data"
    chroma_path = str(data_dir / "chroma_db")

    # ── 步骤 1: 加载向量库 ──
    print("=" * 70)
    print("  步骤 1: 加载向量库")
    embedder = LawEmbedder(chroma_path=chroma_path, device="cuda")
    stats = embedder.get_stats()
    print(f"  法条总数:  {stats['total_chunks']} 条")
    print(f"  嵌入模型:  {stats['model']}")
    print()

    # ── 步骤 2: 完整管道提取审查点 ──
    print("=" * 70)
    print("  步骤 2: PDF → 条款 → 审查点（完整管道）")
    print("=" * 70)

    from ingestion.doc_parser import DocParser
    from agents.dispatcher import ContractDispatcher
    from agents.decomposer import ClauseDecomposer
    from test_decomposer import mock_llm_call

    pdf_file = data_dir / "test_docs" / "《租赁合同》（格式合同）.pdf"
    parser = DocParser(use_mineru=False)
    regions = parser.parse(str(pdf_file))
    dispatcher = ContractDispatcher()
    clauses = dispatcher.dispatch(regions, doc_name=pdf_file.stem)
    print(f"  合同条款:   {len(clauses)} 款（{len(set(c.article_no for c in clauses if c.article_no))} 条）")

    decomposer = ClauseDecomposer(llm_call=mock_llm_call, max_batch_size=5)
    points = decomposer.decompose_all(clauses)
    print(f"  审查点:     {len(points)} 个")
    print()

    # ── 步骤 3: 三阶段检索 ──
    print("=" * 70)
    print("  步骤 3: 三阶段检索（粗排 + 通则兜底 → RRF融合 → 精排截断）")
    print("=" * 70)

    retriever = HybridRetriever(embedder)  # 默认: 粗排50, RRF25, 通则兜底20
    queries = [p.legal_query for p in points]

    # 同时获取粗排结果用于对比展示（取 30 路匹配 coarse_k）
    raw_vector = embedder.batch_search(queries, top_k=retriever.coarse_k)
    raw_bm25 = retriever.bm25.batch_search(queries, top_k=retriever.coarse_k)

    # 三阶段检索
    final_results = retriever.retrieve_for_points(points)

    # ── 步骤 4: 逐条展示（含粗排分路分数 + 精排分数）──
    for i, result in enumerate(final_results):
        point = points[i]
        variants = getattr(point, 'query_variants', [])
        v_info = f" +{len(variants)}变体" if variants else ""

        print(f"\n{'─' * 70}")
        print(f"  [{point.concept_tag}] {point.point}")
        print(f"  查询:  {point.legal_query}{v_info}")
        if variants:
            for v in variants:
                print(f"         ↳ {v}")
        print(f"  来源:  {point.source_clause_id}")
        print(f"  结果数: {len(result.hits)} (阈值截断后)")
        print(f"{'─' * 70}")

        # 构建粗排分数映射
        v_map = {h["chunk_id"]: h["distance"] for h in raw_vector[i]}
        b_map = {h["chunk_id"]: h["bm25_score"] for h in raw_bm25[i]}

        print(f"  {'':<4} {'法条':<8} {'向量cos':>8} {'BM25':>8} {'精排':>8}  内容")
        print(f"  {'':->4} {'':->8} {'':->8} {'':->8} {'':->8}  {'':->40}")

        for rank, hit in enumerate(result.hits, 1):
            cid = hit["chunk_id"]
            v_dist = v_map.get(cid, None)
            b_score = b_map.get(cid, None)
            rerank = hit.get("rerank_score", None)
            article = hit["metadata"].get("article_no", "?")
            preview = hit["text"].replace("\n", " ")[:90]

            v_str = f"{v_dist:.3f}" if v_dist is not None else "  -"
            b_str = f"{b_score:.1f}" if b_score is not None else "  -"
            r_str = f"{rerank:.3f}" if rerank is not None else "  -"

            print(f"  #{rank:<3} [{article:<5}] {v_str:>8} {b_str:>8} {r_str:>8}  {preview}")

    # ── 步骤 5: 汇总 ──
    print(f"\n{'=' * 70}")
    avg_hits = sum(len(r.hits) for r in final_results) / max(len(final_results), 1)
    print(f"  完成: {len(points)} 条查询, 平均 {avg_hits:.1f} 结果/条")
    print(f"  粗排: {retriever.coarse_k}路  |  RRF: {retriever.rrf_k}路  |  Gap≥0.05截断")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
