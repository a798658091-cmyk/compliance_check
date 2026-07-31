"""
全管道端到端测试：PDF → 条款 → 审查点 → 检索 → 风险判断

用法:
    cd backend
    $env:DEEPSEEK_API_KEY = "sk-..."
    python test_risk_agent.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ingestion.doc_parser import DocParser
from agents.dispatcher import ContractDispatcher
from agents.decomposer import create_decomposer
from ingestion.embedder import LawEmbedder
from agents.retriever_agent import HybridRetriever
from agents.risk_agent import create_risk_agent


def main():
    data_dir = Path(__file__).resolve().parent.parent / "data"
    chroma_path = str(data_dir / "chroma_db")
    pdf_file = data_dir / "test_docs" / "《租赁合同》（格式合同）.pdf"

    # ── 步骤 1: 加载向量库 ──
    print("=" * 70)
    print("  步骤 1: 加载向量库")
    embedder = LawEmbedder(chroma_path=chroma_path, device="cuda")
    print(f"  法条: {embedder.get_stats()['total_chunks']} 条")
    print()

    # ── 步骤 2: PDF → 条款 → 审查点 ──
    print("=" * 70)
    print("  步骤 2: PDF → 条款 → 审查点（DeepSeek）")
    print("=" * 70)
    parser = DocParser(use_mineru=False)
    regions = parser.parse(str(pdf_file))
    dispatcher = ContractDispatcher()
    clauses = dispatcher.dispatch(regions, doc_name=pdf_file.stem)
    print(f"  合同条款: {len(clauses)} 款")

    decomposer = create_decomposer()
    points = decomposer.decompose_all(clauses)
    print(f"  审查点:   {len(points)} 个")
    print()

    # ── 步骤 3: 检索法条 ──
    print("=" * 70)
    print("  步骤 3: 检索法条")
    print("=" * 70)
    retriever = HybridRetriever(embedder)  # 使用新默认: 粗排50, RRF25, 通则兜底20
    retrieval_results = retriever.retrieve_for_points(points)
    print(f"  检索结果: {len(retrieval_results)} 条")
    print()

    # ── 步骤 4: 风险分析 ──
    print("=" * 70)
    print("  步骤 4: 风险分析（DeepSeek）")
    print("=" * 70)

    agent = create_risk_agent()
    clause_map = {c.clause_id: c.raw_content for c in clauses}
    risk_results = agent.analyze_all(retrieval_results, clause_map)

    # ── 展示 ──
    status_tags = {
        "RISK_FOUND": "⚠  RISK_FOUND",
        "NO_RISK": "✓  NO_RISK",
        "INSUFFICIENT_EVIDENCE": "?  INSUFFICIENT_EVIDENCE",
    }
    level_icons = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}
    # 注意：同一条款下可能有多个审查点，不能用 source_clause_id 做 key
    # （会互相覆盖）。retrieval_results 与 risk_results 由 analyze_all
    # 按输入顺序一一对应生成，直接 zip 对齐即可；point 则用
    # (source_clause_id, legal_query) 精确匹配回原始审查点。
    point_map = {(p.source_clause_id, p.legal_query): p for p in points}

    for ret, r in zip(retrieval_results, risk_results):
        point = point_map.get((r.clause_id, ret.legal_query))
        tag = status_tags.get(r.status, r.status)
        icon = level_icons.get(r.risk.level, "") if r.risk else ""

        basis_tag = f"  basis={r.reasoning_basis}" if r.reasoning_basis else ""
        print(f"\n{'━' * 70}")
        print(f"  {icon} {tag}  [{r.concept_tag}]  evidence={r.evidence_strength}{basis_tag}")
        print(f"{'━' * 70}")

        clause_text = clause_map.get(r.clause_id, "")
        print(f"\n  📄 合同条款原文:")
        print(f"  {'─' * 60}")
        for line in clause_text.replace("\n", "\n  ").split("\n"):
            print(f"  {line.strip()}")
        print()

        if point:
            print(f"  🔍 legal_query: {point.legal_query}")
            variants = getattr(point, 'query_variants', [])
            if variants:
                for v in variants:
                    print(f"     ↳ {v}")

        if ret and ret.hits:
            print(f"\n  📚 检索法条 top-5:")
            for i, h in enumerate(ret.hits[:5], 1):
                art = h["metadata"].get("article_no", "?")
                score = h.get("rerank_score", 0)
                chapter = h["metadata"].get("chapter_title", "")
                preview = h["text"].split("|")[-1].strip()[:100]
                print(f"  {i}. [{art}] (score={score:.3f}) {chapter}")
                print(f"     {preview}")

        print(f"\n  ⚖ 法律分析:")
        if r.analysis:
            if r.analysis.facts:
                for f in r.analysis.facts:
                    print(f"     事实: {f}")
            if r.analysis.reasoning:
                for s in r.analysis.reasoning:
                    print(f"     → {s}")
        if r.reason:
            print(f"     [证据不足原因] {r.reason}")

        if r.evidence:
            print(f"\n  📜 引用依据:")
            for e in r.evidence:
                print(f"     [{e.relevance}] {e.article} — {e.reason}")

        if r.suggestion:
            print(f"\n  ✏ 建议: [{r.suggestion.action}] {r.suggestion.content}")

        if r.used_articles:
            print(f"  ✅ 采用: {', '.join(r.used_articles)}")
        if r.unused_articles:
            items = ", ".join(f"{u.article}({u.reason})" for u in r.unused_articles)
            print(f"  ❌ 未采用: {items}")

        if r.risk:
            print(f"\n  {'═' * 60}")
            print(f"  结论: [{r.risk.level}] {r.risk.summary}")
            print(f"  {'═' * 60}")

    print(f"\n{'=' * 70}")
    stats = {
        "RISK_FOUND": sum(1 for r in risk_results if r.status == "RISK_FOUND"),
        "NO_RISK": sum(1 for r in risk_results if r.status == "NO_RISK"),
        "INSUFFICIENT_EVIDENCE": sum(
            1 for r in risk_results if r.status == "INSUFFICIENT_EVIDENCE"
        ),
    }
    print(f"  {len(points)} 审查点 → {len(risk_results)} 条结果")
    print(f"  RISK={stats['RISK_FOUND']}  NO={stats['NO_RISK']}  INSUFF={stats['INSUFFICIENT_EVIDENCE']}")
    levels = [r.risk.level for r in risk_results if r.risk]
    if levels:
        print(f"  HIGH={levels.count('HIGH')}  MEDIUM={levels.count('MEDIUM')}  LOW={levels.count('LOW')}")
    basis_list = [r.reasoning_basis for r in risk_results if r.reasoning_basis]
    if basis_list:
        print(
            f"  reasoning_basis: DIRECT={basis_list.count('DIRECT')}  "
            f"ANALOGY={basis_list.count('ANALOGY')}  PRINCIPLE={basis_list.count('PRINCIPLE')}"
        )
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
