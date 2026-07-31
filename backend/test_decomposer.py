"""
测试 decomposer 全流程

用法:
    cd backend

    # 真实 LLM 模式（需先设置 DEEPSEEK_API_KEY 环境变量）
    set DEEPSEEK_API_KEY=sk-...
    python test_decomposer.py

    # Mock 模式（无需 API key，关键词模拟）
    python test_decomposer.py --mock
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ingestion.doc_parser import DocParser, ContentRegion
from agents.dispatcher import ContractDispatcher
from agents.decomposer import (
    ClauseDecomposer,
    DecomposedPoint,
    BatchDecomposition,
    create_decomposer,
)
from agents.prompts import (
    DECOMPOSER_SYSTEM,
    build_decomposer_user_prompt,
)


def mock_llm_call(sys_prompt: str, user_prompt: str) -> str:
    """
    Mock LLM: 根据 system prompt 分流到 classifier 或 decomposer。
    """
    import re

    # ── Classifier 调用 ──
    if "合同条款分类专家" in sys_prompt:
        clauses = re.findall(
            r'<clause id="(clause_\d+)">(.*?)</clause>',
            user_prompt, re.DOTALL,
        )
        verdicts = []
        for cid, content in clauses:
            content = content.strip()
            # 纯信息性条款：签名、地址、电话、银行账号、日期
            is_info = (
                ("签章" in content or "联系电话" in content or "开户行" in content
                 or "账号：" in content or "年 月 日" in content)
                and len(content) < 300
            )
            verdicts.append({
                "clause_id": cid,
                "need_review": not is_info,
                "reason": "仅包含签章、地址、联系方式等元信息" if is_info else "包含双方权利义务",
            })
        return json.dumps({"verdicts": verdicts}, ensure_ascii=False)

    # ── Decomposer 调用 ──
    clauses = re.findall(
        r'--- 条款ID: (clause_\d+) ---\n(.*?)(?=\n--- 条款ID:|\n\n请提取|\Z)',
        user_prompt, re.DOTALL,
    )

    points = []
    for cid, content in clauses:
        content = content.replace("\n", "").strip()
        if len(content) < 10:
            continue

        # 简单关键词匹配模拟 LLM 判断
        text = content

        if "滞纳金" in text or "逾期" in text or "违约金" in text:
            points.append({
                "point": "逾期违约金/滞纳金条款",
                "source_clause_id": cid,
                "legal_query": "合同约定的逾期违约金或滞纳金比例是否超出法律允许的上限",
                "query_variants": [],
                "concept_tag": "违约金",
            })

        if "断水" in text or "断电" in text or "停电" in text or "锁门" in text:
            points.append({
                "point": "出租人可单方中断公用服务或锁门",
                "source_clause_id": cid,
                "legal_query": "出租人能否以逾期未交租金为由中断供水供电或采取锁门措施",
                "query_variants": ["中止供水供电 自力救济", "租赁合同 公用服务中断"],
                "concept_tag": "自力救济",
            })

        if "终止合同" in text or "解除合同" in text or "单方解除" in text:
            points.append({
                "point": "单方解除合同权利",
                "source_clause_id": cid,
                "legal_query": "合同一方在何种条件下可以单方解除合同，需满足哪些法定要件",
                "query_variants": [],
                "concept_tag": "单方解除权",
            })

        if "安全" in text and "责任" in text:
            points.append({
                "point": "安全事故责任全部由乙方承担",
                "source_clause_id": cid,
                "legal_query": "租赁合同中约定承租方承担全部安全事故责任是否有效",
                "query_variants": ["租赁物 安全保障义务 格式条款无效"],
                "concept_tag": "免责条款",
            })

        if "保证金" in text or "履约保证" in text:
            points.append({
                "point": "履约保证金冲抵限制",
                "source_clause_id": cid,
                "legal_query": "租赁合同中履约保证金的收取和退还是否合法",
                "query_variants": ["租赁押金 返还义务", "金钱担保 定金区别", "保证金冲抵租金限制"],
                "concept_tag": "保证金",
            })

        if "不可抗力" in text:
            points.append({
                "point": "不可抗力条款",
                "source_clause_id": cid,
                "legal_query": "合同中的不可抗力条款是否符合法定不可抗力认定标准",
                "query_variants": [],
                "concept_tag": "不可抗力",
            })

        if "优先" in text and ("承租" in text or "租" in text):
            points.append({
                "point": "优先承租权限制条件",
                "source_clause_id": cid,
                "legal_query": "出租方以拖欠费用为由剥夺承租方优先承租权是否合法",
                "query_variants": ["优先承租权 同等条件", "租赁期满 续租 拖欠租金"],
                "concept_tag": "优先承租权",
            })

        if "装修" in text or "改造" in text:
            points.append({
                "point": "装修与改造责任条款",
                "source_clause_id": cid,
                "legal_query": "租赁合同中装修改造的责任划分与补偿规则是否合法",
                "query_variants": ["租赁物改善 添附 费用返还"],
                "concept_tag": "装修责任",
            })

        if "管辖" in text or "争议" in text or "法院" in text:
            points.append({
                "point": "争议管辖条款",
                "source_clause_id": cid,
                "legal_query": "合同中约定由房屋所在地法院管辖是否符合民事诉讼管辖规定",
                "query_variants": ["不动产所在地 专属管辖"],
                "concept_tag": "争议解决",
            })

    # 没匹配到关键词但 classifier 已放过 → 保留通用审查点
    if not points:
        points.append({
            "point": "条款内容需审查",
            "source_clause_id": cid,
            "legal_query": content[:80],
            "query_variants": [],
            "concept_tag": "一般条款",
        })

    result = {"points": points}
    return json.dumps(result, ensure_ascii=False)


def main():
    # ── 步骤 1: 解析 + 分派 ──
    data_dir = Path(__file__).resolve().parent.parent / "data" / "test_docs"
    pdf_file = data_dir / "《租赁合同》（格式合同）.pdf"

    if not pdf_file.exists():
        print(f"❌ 文件不存在: {pdf_file}")
        sys.exit(1)

    print("=" * 70)
    print("  步骤 1: 解析 PDF → ContentRegion")
    print("=" * 70)
    parser = DocParser(use_mineru=False)
    regions = parser.parse(str(pdf_file))
    print(f"  → {len(regions)} 个区域")
    print()

    print("=" * 70)
    print("  步骤 2: 分派 → ClauseItem")
    print("=" * 70)
    dispatcher = ContractDispatcher()
    clauses = dispatcher.dispatch(regions, doc_name="租赁合同（格式合同）")
    print(f"  → {len(clauses)} 款")
    print()

    # ── 步骤 3: 分解 → 审查点 ──
    use_mock = "--mock" in sys.argv

    if use_mock:
        print("=" * 70)
        print("  步骤 3: 分解 → DecomposedPoint（Mock LLM）")
        print("=" * 70)
        decomposer = ClauseDecomposer(
            llm_call=mock_llm_call,
            max_batch_size=5,
            max_workers=4,
        )
    else:
        print("=" * 70)
        print("  步骤 3: 分解 → DecomposedPoint（DeepSeek LLM）")
        print("=" * 70)
        try:
            decomposer = create_decomposer()
        except ValueError as e:
            print(f"❌ {e}")
            print("   提示: 使用 --mock 参数以关键词模拟模式运行")
            sys.exit(1)

    points = decomposer.decompose_all(clauses)

    # ── 展示中间结果: 分组情况 ──
    groups = decomposer.group_by_article(clauses)
    print(f"\n  按「条」分组: {len(groups)} 组")
    for art_no, group_clauses in groups.items():
        title = group_clauses[0].article_title if group_clauses else ""
        cids = [c.clause_id for c in group_clauses]
        print(f"    {art_no} ({title}): {len(group_clauses)} 款 → {cids}")

    # ── 展示中间结果: 批次划分 ──
    batches = decomposer._make_batches(clauses)
    print(f"\n  批次划分: {len(batches)} 批 (max_batch=5)")
    for b in batches:
        label = b.article_no
        if b.batch_index > 0:
            label += f" (第{b.batch_index + 1}批)"
        cids = [c.clause_id for c in b.clauses]
        print(f"    {label}: {len(b.clauses)} 款 → {cids}")

    # ── 展示最终结果 ──
    print(f"\n  最终审查点: {len(points)} 个\n")
    print("=" * 70)
    print(f"  {'#':<4} {'concept_tag':<12} {'source':<14} {'point'}")
    print("=" * 70)
    for i, p in enumerate(points, 1):
        print(f"  {i:<4} {p.concept_tag:<12} {p.source_clause_id:<14} {p.point}")
    print(f"\n  {'#':<4} {'concept_tag':<12} {'legal_query'}")
    print("-" * 70)
    for i, p in enumerate(points, 1):
        print(f"  {i:<4} {p.concept_tag:<12} {p.legal_query}")
    print()
    print("=" * 70)
    print(f"  完成: {len(clauses)} 款 → {len(batches)} 批 LLM → {len(points)} 个审查点")
    print("=" * 70)


if __name__ == "__main__":
    main()
