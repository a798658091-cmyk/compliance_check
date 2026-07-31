"""合同合规审查离线评测。

默认评测分成两部分：

1. RAG 法条检索：Hit@K、Recall@K、MRR。
2. 最终三分类：RISK_FOUND / NO_RISK / INSUFFICIENT_EVIDENCE 的 accuracy、
   每类 precision/recall/F1、macro-F1 和混淆矩阵。

参考标签使用“条款文本锚点 + 审查点关键词”定位结果，不依赖易变化的 clause_id
或 result_id，因此切换 MinerU/纯文本解析后仍可复用。

``--run-parser`` 只是可选的 MinerU / Dispatcher 结构自检，不属于默认指标。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GOLD = Path(__file__).resolve().parent / "labeled_cases" / "contracts_gold.json"
DEFAULT_DOCS = PROJECT_ROOT / "data" / "test_docs"
DEFAULT_REPORTS = PROJECT_ROOT / "data" / "results"
VALID_STATUSES = {"RISK_FOUND", "NO_RISK", "INSUFFICIENT_EVIDENCE"}


def _norm(value: Any) -> str:
    """去掉空白和标点，降低 PDF 换行、全半角标点对锚点匹配的影响。"""
    return "".join(
        char.lower()
        for char in str(value or "")
        if char.isalnum() or "\u4e00" <= char <= "\u9fff"
    )


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path} 顶层必须是 JSON object")
    return value


def _article_name(value: Any) -> str:
    """从长路径或证据文本中提取“第……条”，提取不到时返回归一化全文。"""
    text = str(value or "")
    match = re.search(r"第[零〇一二三四五六七八九十百千万两\d]+条", text)
    return _norm(match.group(0) if match else text)


def _iter_evidence_articles(result: dict[str, Any]) -> Iterable[str]:
    risk = result.get("risk_result") or {}
    for evidence in risk.get("evidence") or []:
        if isinstance(evidence, dict):
            yield str(evidence.get("article") or "")
        elif evidence:
            yield str(evidence)
    for article in risk.get("used_articles") or []:
        if isinstance(article, dict):
            yield str(article.get("article_no") or article.get("article") or "")
        else:
            yield str(article)

    review = result.get("review_result") or {}
    for article in review.get("fallback_new_articles") or []:
        if isinstance(article, dict):
            yield str(article.get("article_no") or article.get("article") or "")
        else:
            yield str(article)

    trace = (result.get("final_decision") or {}).get("evidence_trace") or {}
    for key in ("risk_agent_evidence", "local_fallback_articles"):
        for article in trace.get(key) or []:
            if isinstance(article, dict):
                yield str(article.get("article_no") or article.get("article") or "")
            else:
                yield str(article)


def _retrieved_article_ranking(result: dict[str, Any]) -> list[str]:
    """按 Retriever 排名返回法条编号；同一法条仅保留首次出现。"""
    retrieval = result.get("retrieval_result") or {}
    ranking: list[str] = []
    seen: set[str] = set()
    for hit in retrieval.get("hits") or []:
        metadata = hit.get("metadata") or {}
        raw_article = hit.get("article_no") or metadata.get("article_no")
        article = _article_name(raw_article)
        if article and article not in seen:
            seen.add(article)
            ranking.append(article)
    return ranking


def _retrieval_case_evaluation(
    case: dict[str, Any],
    result: dict[str, Any] | None,
    cutoffs: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, Any] | None:
    """计算单个法律问题的检索命中；无参考法条的案例不进入 RAG 指标。"""
    references = list(
        case.get("retrieval_relevant_articles")
        or case.get("acceptable_articles")
        or []
    )
    relevant = {_article_name(article) for article in references if article}
    if not relevant:
        return None

    ranking = _retrieved_article_ranking(result or {})
    available = bool(
        result is not None and result.get("retrieval_result") is not None
    )
    first_relevant_rank = next(
        (
            index
            for index, article in enumerate(ranking, 1)
            if article in relevant
        ),
        None,
    )
    hits = {
        f"hit_at_{cutoff}": bool(
            relevant.intersection(ranking[:cutoff])
        )
        for cutoff in cutoffs
    }
    recalls = {
        f"recall_at_{cutoff}": round(
            len(relevant.intersection(ranking[:cutoff])) / len(relevant),
            4,
        )
        for cutoff in cutoffs
    }
    return {
        "case_id": case["case_id"],
        "available": available,
        "reference_articles": references,
        "retrieved_articles": ranking,
        "first_relevant_rank": first_relevant_rank,
        "reciprocal_rank": (
            round(1 / first_relevant_rank, 4)
            if first_relevant_rank else 0.0
        ),
        **hits,
        **recalls,
    }


def _result_text(result: dict[str, Any]) -> str:
    clause = result.get("clause") or {}
    return str(clause.get("raw_content") or clause.get("text") or "")


def _point_text(result: dict[str, Any]) -> str:
    point = result.get("review_point") or {}
    return " ".join(
        str(point.get(key) or "")
        for key in ("point", "legal_query", "concept_tag")
    )


def _actual_action(result: dict[str, Any]) -> str | None:
    final = result.get("final_decision") or {}
    suggestion = final.get("suggestion")
    if isinstance(suggestion, dict) and suggestion.get("action"):
        return str(suggestion["action"])
    # Reviewer 改判后如果要求重新生成建议，旧建议不再代表最终决定。
    if final.get("suggestion_requires_regeneration"):
        return None
    suggestion = (result.get("risk_result") or {}).get("suggestion")
    if isinstance(suggestion, dict) and suggestion.get("action"):
        return str(suggestion["action"])
    return None


def _match_case(
    case: dict[str, Any],
    results: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, float]:
    """返回与参考案例最接近的一条模型结果及匹配分数。"""
    candidates = [
        (score, result)
        for result in results
        if (score := _case_result_score(case, result)) is not None
    ]
    if not candidates:
        return None, 0.0
    score, result = max(candidates, key=lambda item: item[0])
    return result, score


def _case_result_score(
    case: dict[str, Any],
    result: dict[str, Any],
) -> float | None:
    """计算一个参考审查点与一条模型结果的定位相似度。"""
    anchor = _norm(case.get("clause_anchor"))
    keywords = [_norm(item) for item in case.get("point_keywords") or [] if _norm(item)]
    clause = _norm(_result_text(result))
    point = _norm(_point_text(result))
    if not clause:
        return None

    if anchor and anchor in clause:
        anchor_score = 1.0
    elif anchor:
        anchor_score = SequenceMatcher(None, anchor, clause).ratio()
        if anchor_score < 0.48:
            return None
    else:
        anchor_score = 0.5

    hit_count = sum(1 for keyword in keywords if keyword in point)
    if keywords and hit_count == 0:
        keyword_score = max(
            (SequenceMatcher(None, keyword, point).ratio() for keyword in keywords),
            default=0.0,
        )
    else:
        keyword_score = hit_count / max(1, len(keywords))

    # 条款锚点优先，审查点关键词用于同一条款有多个审查点时消歧。
    score = anchor_score * 0.72 + keyword_score * 0.28
    minimum = 0.58 if keywords else 0.52
    return score if score >= minimum else None


def _assign_cases_one_to_one(
    cases: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> dict[int, tuple[dict[str, Any], float]]:
    """用贪心最大权匹配确保一个模型审查点不会重复命中多个参考问题。"""
    edges: list[tuple[float, int, int]] = []
    for case_index, case in enumerate(cases):
        for result_index, result in enumerate(results):
            score = _case_result_score(case, result)
            if score is not None:
                edges.append((score, case_index, result_index))

    assigned_cases: set[int] = set()
    assigned_results: set[int] = set()
    assignments: dict[int, tuple[dict[str, Any], float]] = {}
    for score, case_index, result_index in sorted(edges, reverse=True):
        if case_index in assigned_cases or result_index in assigned_results:
            continue
        assigned_cases.add(case_index)
        assigned_results.add(result_index)
        assignments[case_index] = (results[result_index], score)
    return assignments


@dataclass
class CaseEvaluation:
    case_id: str
    matched: bool
    match_score: float
    result_id: str | None
    expected_status: str
    acceptable_statuses: list[str]
    actual_status: str | None
    strict_status_correct: bool
    acceptable_status_correct: bool
    expected_actions: list[str]
    actual_action: str | None
    action_correct: bool | None
    article_required: bool
    acceptable_articles: list[str]
    actual_articles: list[str]
    article_correct: bool | None
    forbidden_articles: list[str]
    forbidden_article_hits: list[str]
    rationale: str


def _evaluate_case(
    case: dict[str, Any],
    result: dict[str, Any] | None,
    match_score: float,
) -> CaseEvaluation:
    expected = str(case["expected_status"])
    acceptable = list(case.get("acceptable_statuses") or [expected])
    expected_actions = list(case.get("expected_actions") or [])
    acceptable_articles = list(case.get("acceptable_articles") or [])
    forbidden_articles = list(case.get("forbidden_articles") or [])
    article_required = bool(case.get("article_required", False))

    actual_status = None
    actual_action = None
    actual_articles: list[str] = []
    forbidden_hits: list[str] = []
    if result is not None:
        actual_status = str(
            result.get("final_status")
            or (result.get("final_decision") or {}).get("status")
            or (result.get("risk_result") or {}).get("status")
            or ""
        )
        actual_action = _actual_action(result)
        actual_articles = sorted(
            {
                article
                for article in (_article_name(item) for item in _iter_evidence_articles(result))
                if article
            }
        )
        forbidden_norm = {_article_name(item): item for item in forbidden_articles}
        forbidden_hits = [
            forbidden_norm[item]
            for item in actual_articles
            if item in forbidden_norm
        ]

    acceptable_norm = {_article_name(item) for item in acceptable_articles}
    if not article_required:
        article_correct: bool | None = None
    else:
        article_correct = bool(acceptable_norm.intersection(actual_articles))

    if not expected_actions:
        action_correct: bool | None = None
    else:
        action_correct = actual_action in expected_actions

    return CaseEvaluation(
        case_id=str(case["case_id"]),
        matched=result is not None,
        match_score=round(match_score, 4),
        result_id=str(result.get("result_id")) if result else None,
        expected_status=expected,
        acceptable_statuses=acceptable,
        actual_status=actual_status,
        strict_status_correct=actual_status == expected,
        acceptable_status_correct=actual_status in acceptable,
        expected_actions=expected_actions,
        actual_action=actual_action,
        action_correct=action_correct,
        article_required=article_required,
        acceptable_articles=acceptable_articles,
        actual_articles=actual_articles,
        article_correct=article_correct,
        forbidden_articles=forbidden_articles,
        forbidden_article_hits=forbidden_hits,
        rationale=str(case.get("rationale") or ""),
    )


def _ratio(values: Iterable[bool]) -> float | None:
    items = list(values)
    if not items:
        return None
    return round(sum(items) / len(items), 4)


def _status_classification_metrics(
    cases: list[CaseEvaluation],
) -> tuple[dict[str, dict[str, float | int | None]], float | None]:
    """按主参考标签计算三类状态的 precision / recall / F1。"""
    per_class: dict[str, dict[str, float | int | None]] = {}
    f1_values: list[float] = []
    for label in sorted(VALID_STATUSES):
        true_positive = sum(
            item.expected_status == label and item.actual_status == label
            for item in cases
        )
        false_positive = sum(
            item.expected_status != label and item.actual_status == label
            for item in cases
        )
        false_negative = sum(
            item.expected_status == label and item.actual_status != label
            for item in cases
        )
        support = sum(item.expected_status == label for item in cases)
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else (0.0 if support else None)
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else None
        )
        if precision is None or recall is None:
            f1 = None
        elif precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        if support and f1 is not None:
            f1_values.append(f1)
        per_class[label] = {
            "precision": round(precision, 4) if precision is not None else None,
            "recall": round(recall, 4) if recall is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
            "support": support,
        }
    macro_f1 = round(sum(f1_values) / len(f1_values), 4) if f1_values else None
    return per_class, macro_f1


def _confusion_matrix(cases: list[CaseEvaluation]) -> dict[str, dict[str, int]]:
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for item in cases:
        confusion[item.expected_status][item.actual_status or "UNMATCHED"] += 1
    return {
        expected: dict(actuals)
        for expected, actuals in sorted(confusion.items())
    }


def evaluate_report(
    document: dict[str, Any],
    report: dict[str, Any],
    details: bool = False,
) -> dict[str, Any]:
    results = list(report.get("results") or [])
    cases = list(document.get("cases") or [])
    assignments = _assign_cases_one_to_one(cases, results)
    case_results: list[CaseEvaluation] = []

    for case_index, case in enumerate(cases):
        matched, score = assignments.get(case_index, (None, 0.0))
        evaluated = _evaluate_case(case, matched, score)
        case_results.append(evaluated)

    matched_cases = [item for item in case_results if item.matched]
    risk_agent_cases: list[CaseEvaluation] = []
    for case_index, evaluated in enumerate(case_results):
        assigned = assignments.get(case_index)
        if not evaluated.matched or assigned is None:
            continue
        result = assigned[0]
        before_status = str(
            (result.get("risk_result") or {}).get("status") or ""
        )
        risk_agent_cases.append(
            replace(
                evaluated,
                actual_status=before_status,
                strict_status_correct=before_status == evaluated.expected_status,
                acceptable_status_correct=(
                    before_status in evaluated.acceptable_statuses
                ),
            )
        )

    risk_per_class, risk_macro_f1 = _status_classification_metrics(
        risk_agent_cases
    )
    final_per_class, final_macro_f1 = _status_classification_metrics(
        matched_cases
    )
    risk_accuracy = _ratio(
        item.strict_status_correct for item in risk_agent_cases
    )
    final_accuracy = _ratio(
        item.strict_status_correct for item in matched_cases
    )
    risk_relaxed_accuracy = _ratio(
        item.acceptable_status_correct for item in risk_agent_cases
    )
    final_relaxed_accuracy = _ratio(
        item.acceptable_status_correct for item in matched_cases
    )
    reviewer_improved = sum(
        not before.strict_status_correct and after.strict_status_correct
        for before, after in zip(risk_agent_cases, matched_cases)
    )
    reviewer_worsened = sum(
        before.strict_status_correct and not after.strict_status_correct
        for before, after in zip(risk_agent_cases, matched_cases)
    )
    reviewer_status_changed = sum(
        before.actual_status != after.actual_status
        for before, after in zip(risk_agent_cases, matched_cases)
    )
    retrieval_cases = [
        retrieval_case
        for case_index, case in enumerate(cases)
        if (
            retrieval_case := _retrieval_case_evaluation(
                case,
                assignments.get(case_index, (None, 0.0))[0],
            )
        ) is not None
    ]
    available_retrieval_cases = [
        item for item in retrieval_cases if item["available"]
    ]
    rag_cutoffs = (1, 3, 5, 10)
    if available_retrieval_cases:
        rag_metrics: dict[str, Any] = {
            "reference_query_count": len(retrieval_cases),
            "available_query_count": len(available_retrieval_cases),
            "retrieval_data_coverage": round(
                len(available_retrieval_cases) / len(retrieval_cases), 4
            ) if retrieval_cases else None,
            "mrr": round(
                sum(item["reciprocal_rank"] for item in available_retrieval_cases)
                / len(available_retrieval_cases),
                4,
            ),
        }
        for cutoff in rag_cutoffs:
            rag_metrics[f"hit_rate_at_{cutoff}"] = _ratio(
                item[f"hit_at_{cutoff}"]
                for item in available_retrieval_cases
            )
            rag_metrics[f"macro_recall_at_{cutoff}"] = round(
                sum(
                    item[f"recall_at_{cutoff}"]
                    for item in available_retrieval_cases
                ) / len(available_retrieval_cases),
                4,
            )
        rag_metrics["precision_note"] = (
            "参考法条不是对所有相关法条的穷尽相关性标注，因此不计算 "
            "Precision@K；Hit@K、Recall@K 和 MRR 可稳定比较版本。"
        )
    else:
        rag_metrics = {
            "reference_query_count": len(retrieval_cases),
            "available_query_count": 0,
            "retrieval_data_coverage": 0.0 if retrieval_cases else None,
            "mrr": None,
            **{
                metric: None
                for cutoff in rag_cutoffs
                for metric in (
                    f"hit_rate_at_{cutoff}",
                    f"macro_recall_at_{cutoff}",
                )
            },
            "precision_note": (
                "该报告未保存 retrieval_result 排序候选；请通过当前 "
                "LangGraph 流水线重新生成报告后再评 RAG。"
            ),
        }
    point_recall = _ratio(item.matched for item in case_results)

    metrics = {
        "case_count": len(case_results),
        "predicted_review_point_count": len(results),
        "matched_case_count": len(matched_cases),
        "reference_point_recall": point_recall,
        "risk_agent_status_accuracy": risk_accuracy,
        "risk_agent_relaxed_status_accuracy": risk_relaxed_accuracy,
        "risk_agent_status_macro_f1": risk_macro_f1,
        "risk_agent_status_per_class": risk_per_class,
        "final_status_accuracy": final_accuracy,
        "final_relaxed_status_accuracy": final_relaxed_accuracy,
        "final_status_macro_f1": final_macro_f1,
        "final_status_per_class": final_per_class,
        "reviewer_accuracy_delta": (
            round(final_accuracy - risk_accuracy, 4)
            if final_accuracy is not None and risk_accuracy is not None
            else None
        ),
        "reviewer_status_changed_count": reviewer_status_changed,
        "reviewer_improved_count": reviewer_improved,
        "reviewer_worsened_count": reviewer_worsened,
    }
    payload: dict[str, Any] = {
        "doc_id": document["doc_id"],
        "file_name": document["file_name"],
        "report_generated_at": report.get("generated_at"),
        "metrics": metrics,
        "rag_metrics": rag_metrics,
        "risk_agent_confusion_matrix": _confusion_matrix(risk_agent_cases),
        "final_confusion_matrix": _confusion_matrix(matched_cases),
    }
    if details:
        payload["cases"] = [asdict(item) for item in case_results]
        payload["retrieval_cases"] = retrieval_cases
    return payload


def _report_candidates(reports_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    candidates: list[tuple[Path, dict[str, Any]]] = []
    if not reports_dir.exists():
        return candidates
    for path in reports_dir.glob("*_合规审查结果.json"):
        try:
            candidates.append((path, _load_json(path)))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"跳过无法读取的报告 {path.name}: {exc}", file=sys.stderr)
    return candidates


def _find_report(
    document: dict[str, Any],
    reports: list[tuple[Path, dict[str, Any]]],
) -> tuple[Path, dict[str, Any]] | None:
    expected_name = document["file_name"]
    expected_stem = Path(expected_name).stem
    for path, report in reports:
        source_name = Path(str(report.get("source_file") or "")).name
        if source_name == expected_name or path.name.startswith(expected_stem):
            return path, report
    return None


def _count_articles(clauses: list[Any]) -> int:
    return len({clause.article_no for clause in clauses if clause.article_no})


def _in_range(value: int, expected: dict[str, Any], prefix: str) -> bool:
    exact = expected.get(f"{prefix}_exact")
    if exact is not None:
        return value == int(exact)
    minimum = int(expected.get(f"{prefix}_min", 0))
    maximum = int(expected.get(f"{prefix}_max", 10**9))
    return minimum <= value <= maximum


def evaluate_parser(
    document: dict[str, Any],
    docs_dir: Path,
) -> dict[str, Any]:
    # 延迟导入，避免只评已有报告时加载 MinerU 相关依赖。
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from backend.agents.dispatcher import ContractDispatcher
    from backend.ingestion.doc_parser import DocParser

    path = docs_dir / document["file_name"]
    expected = document.get("expected_parser") or {}
    if not path.exists():
        return {
            "doc_id": document["doc_id"],
            "file_name": document["file_name"],
            "passed": False,
            "error": f"文件不存在: {path}",
        }

    regions = DocParser(use_mineru=True).parse(str(path))
    clauses = ContractDispatcher().dispatch(regions, doc_name=path.stem)
    pages = sorted({region.page_num for region in regions if region.page_num})
    valid_bbox = sum(
        1
        for region in regions
        if len(region.bbox) == 4
        and region.bbox[2] > region.bbox[0]
        and region.bbox[3] > region.bbox[1]
    )
    bbox_ratio = valid_bbox / len(regions) if regions else 0.0
    observed = {
        "page_count": len(pages),
        "pages": pages,
        "region_count": len(regions),
        "article_count": _count_articles(clauses),
        "clause_count": len(clauses),
        "valid_bbox_ratio": round(bbox_ratio, 4),
    }
    checks = {
        "page_count": _in_range(observed["page_count"], expected, "page_count"),
        "region_count": _in_range(observed["region_count"], expected, "region_count"),
        "article_count": _in_range(observed["article_count"], expected, "article_count"),
        "clause_count": _in_range(observed["clause_count"], expected, "clause_count"),
        "valid_bbox_ratio": bbox_ratio
        >= float(expected.get("valid_bbox_ratio_min", 0.0)),
    }
    return {
        "doc_id": document["doc_id"],
        "file_name": document["file_name"],
        "passed": all(checks.values()),
        "observed": observed,
        "checks": checks,
    }


def _print_report_summary(items: list[dict[str, Any]]) -> None:
    if not items:
        print("没有找到可评测的结果报告。")
        return
    print("\n审查结果评测")
    print("-" * 126)
    print(
        f"{'文档':<22} {'样本匹配':>10} {'RAG Hit@5':>10} "
        f"{'RAG Recall@5':>13} {'MRR':>8} "
        f"{'RiskAgent':>10} {'Reviewer':>10} {'宽松准确率':>12} {'复核变化':>10}"
    )
    for item in items:
        metrics = item["metrics"]
        rag_metrics = item.get("rag_metrics") or {}

        def percent(container: dict[str, Any], key: str) -> str:
            value = container.get(key)
            return "-" if value is None else f"{value * 100:.1f}%"

        print(
            f"{item['doc_id']:<22} "
            f"{percent(metrics, 'reference_point_recall'):>10} "
            f"{percent(rag_metrics, 'hit_rate_at_5'):>10} "
            f"{percent(rag_metrics, 'macro_recall_at_5'):>13} "
            f"{percent(rag_metrics, 'mrr'):>8} "
            f"{percent(metrics, 'risk_agent_status_accuracy'):>10} "
            f"{percent(metrics, 'final_status_accuracy'):>10} "
            f"{percent(metrics, 'final_relaxed_status_accuracy'):>12} "
            f"{percent(metrics, 'reviewer_accuracy_delta'):>10}"
        )


def _print_parser_summary(items: list[dict[str, Any]]) -> None:
    print("\nMinerU / 条款拆分评测")
    print("-" * 92)
    for item in items:
        if item.get("error"):
            print(f"{item['doc_id']}: FAIL - {item['error']}")
            continue
        observed = item["observed"]
        state = "PASS" if item["passed"] else "FAIL"
        print(
            f"{item['doc_id']}: {state} | "
            f"{observed['page_count']} 页, {observed['region_count']} 区域, "
            f"{observed['article_count']} 节, {observed['clause_count']} 条款, "
            f"有效 bbox {observed['valid_bbox_ratio'] * 100:.1f}%"
        )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="合同合规审查离线评测")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD, help="参考标签 JSON")
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS, help="结果报告目录")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS, help="PDF 测试文档目录")
    parser.add_argument(
        "--doc-id",
        action="append",
        help="只评指定 doc_id；可重复传入，默认评全部文档",
    )
    parser.add_argument(
        "--run-parser",
        action="store_true",
        help="实际调用 MinerU 和 Dispatcher 做解析结构评测（较慢）",
    )
    parser.add_argument("--details", action="store_true", help="在输出 JSON 中保留逐案例详情")
    parser.add_argument("--output", type=Path, help="将评测结果写入 JSON 文件")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="缺少任何文档报告或评测不通过时返回非零退出码",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    gold = _load_json(args.gold)
    documents = list(gold.get("documents") or [])
    if not documents:
        raise ValueError("参考标签中没有 documents")
    if args.doc_id:
        selected = set(args.doc_id)
        known = {str(document.get("doc_id")) for document in documents}
        unknown = selected - known
        if unknown:
            raise ValueError(f"未知 doc_id: {', '.join(sorted(unknown))}")
        documents = [
            document for document in documents
            if document.get("doc_id") in selected
        ]

    reports = _report_candidates(args.reports)
    report_evaluations: list[dict[str, Any]] = []
    missing_reports: list[str] = []
    for document in documents:
        found = _find_report(document, reports)
        if found is None:
            missing_reports.append(document["file_name"])
            continue
        path, report = found
        evaluated = evaluate_report(document, report, details=args.details)
        evaluated["report_file"] = str(path.resolve())
        report_evaluations.append(evaluated)

    parser_evaluations: list[dict[str, Any]] = []
    if args.run_parser:
        for document in documents:
            print(f"正在解析 {document['file_name']} ...", flush=True)
            parser_evaluations.append(evaluate_parser(document, args.docs))

    _print_report_summary(report_evaluations)
    if missing_reports:
        print("\n尚无审查结果（不计入准确率）:")
        for name in missing_reports:
            print(f"  - {name}")
    if args.run_parser:
        _print_parser_summary(parser_evaluations)

    payload = {
        "eval_version": "1.0",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "gold_file": str(args.gold.resolve()),
        "report_evaluations": report_evaluations,
        "missing_reports": missing_reports,
        "parser_evaluations": parser_evaluations,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(f"\n评测结果已写入: {args.output.resolve()}")

    failed = False
    if args.strict:
        failed = bool(missing_reports)
        failed = failed or any(not item.get("passed") for item in parser_evaluations)
        failed = failed or any(
            (item["metrics"].get("reference_point_recall") or 0.0) < 1.0
            for item in report_evaluations
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
