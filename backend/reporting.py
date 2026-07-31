"""审查报告组装、持久化、人工确认与导出服务。"""

from __future__ import annotations

import copy
import html
import json
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from .config.settings import CHROMA_DB_PATH, DEEPSEEK_API_KEY


logger = logging.getLogger("compliance_reporting")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
TEST_DOCS_DIR = PROJECT_ROOT / "data" / "test_docs"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
HUMAN_REVIEWS_DIR = PROJECT_ROOT / "data" / "human_reviews"

STATUS_LABELS = {
    "RISK_FOUND": "风险",
    "NO_RISK": "保留",
    "INSUFFICIENT_EVIDENCE": "待定",
}
REVIEW_STATES = {"PENDING", "CONFIRMED", "MODIFIED"}
FINAL_STATUSES = set(STATUS_LABELS)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def model_dump(value: Any) -> Any:
    """把 Pydantic、dataclass 容器转换为可 JSON 序列化的数据。"""
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return value


def serialize_retrieval_result(
    value: Any | None,
) -> dict[str, Any] | None:
    """保留 Retriever 排序候选，供离线计算检索指标。"""
    if value is None:
        return None

    serialized_hits: list[dict[str, Any]] = []
    for rank, hit in enumerate(value.hits, 1):
        metadata = dict(hit.get("metadata") or {})
        serialized_hits.append(
            {
                "rank": rank,
                "chunk_id": hit.get("chunk_id"),
                "text": hit.get("text"),
                "metadata": metadata,
                "article_no": metadata.get("article_no"),
                "rerank_score": (
                    float(hit["rerank_score"])
                    if hit.get("rerank_score") is not None
                    else None
                ),
                "rrf_score": (
                    float(hit["rrf_score"])
                    if hit.get("rrf_score") is not None
                    else None
                ),
                "distance": (
                    float(hit["distance"])
                    if hit.get("distance") is not None
                    else None
                ),
                "is_fallback": bool(hit.get("is_fallback", False)),
            }
        )

    return {
        "legal_query": value.legal_query,
        "source_clause_id": value.source_clause_id,
        "concept_tag": value.concept_tag,
        "needs_react": value.needs_react,
        "hits": serialized_hits,
    }


def _risk_snapshot(
    status: str,
    risk: Any,
    *,
    evidence_strength: str | None = None,
) -> dict[str, Any]:
    risk_data = model_dump(risk) if risk else None
    return {
        "status": status,
        "risk_level": risk_data.get("level") if risk_data else None,
        "risk_category": risk_data.get("category") if risk_data else None,
        "risk_summary": risk_data.get("summary") if risk_data else None,
        "evidence_strength": evidence_strength,
    }


def build_review_change(risk: Any, review: Any | None) -> dict[str, Any]:
    """构建 Reviewer 前后的结构化变化记录。"""
    before = _risk_snapshot(
        risk.status,
        risk.risk,
        evidence_strength=risk.evidence_strength,
    )
    after = (
        _risk_snapshot(review.final_status, review.final_risk)
        if review
        else dict(before)
    )
    status_changed = before["status"] != after["status"]
    risk_level_changed = before["risk_level"] != after["risk_level"]
    risk_category_changed = (
        before["risk_category"] != after["risk_category"]
    )

    if review is None:
        change_type = "DIRECT_PASSTHROUGH"
        explanation = "DIRECT 结论无需重点复核，最终结果直接沿用 RiskAgent。"
    elif status_changed:
        change_type = "STATUS_CHANGED"
        explanation = review.review_notes
    elif risk_level_changed or risk_category_changed:
        change_type = "RISK_DETAIL_CHANGED"
        explanation = review.review_notes
    else:
        change_type = "REVIEWED_UNCHANGED"
        explanation = review.review_notes

    return {
        "reviewed": review is not None,
        "change_type": change_type,
        "status_changed": status_changed,
        "risk_level_changed": risk_level_changed,
        "risk_category_changed": risk_category_changed,
        "before": before,
        "after": after,
        "verdict": review.verdict if review else "NOT_REQUIRED",
        "analogy_validity": review.analogy_validity if review else None,
        "explanation": explanation,
        "evidence_added": {
            "local_articles": (
                list(review.fallback_new_articles) if review else []
            ),
            "external_sources": (
                list(review.external_search_sources) if review else []
            ),
        },
    }


def build_final_decision(risk: Any, review: Any | None) -> dict[str, Any]:
    """把 RiskAgent 与 Reviewer 结果合并为下游可直接使用的最终决策。"""
    if review:
        final_status = review.final_status
        final_risk = model_dump(review.final_risk) if review.final_risk else None
        if review.verdict == "RESOLVED_BY_EXTERNAL_SEARCH":
            decision_source = "REVIEWER_EXTERNAL_SEARCH"
        elif review.verdict == "RESOLVED_BY_FALLBACK":
            decision_source = "REVIEWER_LOCAL_FALLBACK"
        else:
            decision_source = "REVIEWER_VALIDATION"
        conclusion_changed = final_status != risk.status
        explanation = review.review_notes
    else:
        final_status = risk.status
        final_risk = model_dump(risk.risk) if risk.risk else None
        decision_source = "RISK_AGENT_DIRECT"
        conclusion_changed = False
        explanation = "DIRECT 结论直接沿用。"

    suggestion = None
    suggestion_requires_regeneration = False
    if conclusion_changed:
        suggestion_requires_regeneration = True
    else:
        suggestion = model_dump(risk.suggestion) if risk.suggestion else None

    return {
        "status": final_status,
        "risk": final_risk,
        "decision_source": decision_source,
        "explanation": explanation,
        "suggestion": suggestion,
        "suggestion_requires_regeneration": suggestion_requires_regeneration,
        "requires_manual_review": (
            final_status == "INSUFFICIENT_EVIDENCE"
            or bool(review and review.requires_external_search)
        ),
        "evidence_trace": {
            "risk_agent_evidence": [
                model_dump(item) for item in risk.evidence
            ],
            "local_fallback_articles": (
                list(review.fallback_new_articles) if review else []
            ),
            "external_sources": (
                list(review.external_search_sources) if review else []
            ),
        },
    }


def build_clause_summaries(
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """按合同条款汇总多个审查点，便于人工阅读和前端展示。"""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        clause_id = item["risk_result"]["clause_id"]
        grouped.setdefault(clause_id, []).append(item)

    level_rank = {None: 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}
    summaries: list[dict[str, Any]] = []
    for clause_id, group in grouped.items():
        clause = group[0].get("clause") or {}
        statuses = Counter(
            item["final_decision"]["status"] for item in group
        )
        levels = [
            item["final_decision"]["risk"].get("level")
            if item["final_decision"]["risk"]
            else None
            for item in group
        ]
        highest_level = max(levels, key=lambda value: level_rank.get(value, 0))
        if statuses.get("RISK_FOUND"):
            overall_status = "RISK_FOUND"
        elif statuses.get("INSUFFICIENT_EVIDENCE"):
            overall_status = "INSUFFICIENT_EVIDENCE"
        else:
            overall_status = "NO_RISK"

        summaries.append(
            {
                "clause_id": clause_id,
                "article_no": clause.get("article_no", ""),
                "article_title": clause.get("article_title", ""),
                "clause_no": clause.get("clause_no", ""),
                "raw_content": clause.get("raw_content", ""),
                "review_point_count": len(group),
                "result_ids": [item["result_id"] for item in group],
                "overall_status": overall_status,
                "final_statuses": dict(statuses),
                "highest_risk_level": highest_level,
                "requires_manual_review": any(
                    item["final_decision"]["requires_manual_review"]
                    for item in group
                ),
            }
        )
    return summaries


def default_output_path(contract_path: Path) -> Path:
    return RESULTS_DIR / f"{contract_path.stem}_合规审查结果.json"


def validate_runtime(contract_path: Path) -> None:
    """在启动耗时任务前检查输入、API 和法条缓存。"""
    if not contract_path.is_file():
        raise FileNotFoundError(f"合同文件不存在：{contract_path}")
    if contract_path.suffix.lower() not in {".pdf", ".txt"}:
        raise ValueError(f"暂不支持的文件类型：{contract_path.suffix}")
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("未配置 DEEPSEEK_API_KEY，无法调用审查模型。")

    chroma_dir = Path(CHROMA_DB_PATH)
    required_cache = (
        chroma_dir / "embeddings.npy",
        chroma_dir / "documents.json",
    )
    missing = [str(path) for path in required_cache if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "法条向量库不完整，缺少：" + "、".join(missing)
        )


def safe_named_file(
    base: Path,
    name: str,
    suffixes: set[str],
    *,
    must_exist: bool = True,
) -> Path:
    """只允许访问指定目录正下方的文件，避免路径穿越。"""
    if not name or Path(name).name != name:
        raise ValueError("文件名不合法")
    path = (base / name).resolve()
    if path.parent != base.resolve() or path.suffix.lower() not in suffixes:
        raise ValueError("文件类型或路径不合法")
    if must_exist and not path.is_file():
        raise FileNotFoundError(name)
    return path


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} 不是有效的报告对象")
    return value


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def list_contracts() -> list[dict[str, Any]]:
    TEST_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    return [
        {
            "name": path.name,
            "size": path.stat().st_size,
            "modified_at": datetime.fromtimestamp(
                path.stat().st_mtime
            ).astimezone().isoformat(timespec="seconds"),
        }
        for path in sorted(
            TEST_DOCS_DIR.iterdir(),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt"}
    ]


def list_reports() -> list[dict[str, Any]]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    for path in sorted(
        RESULTS_DIR.glob("*.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    ):
        try:
            report = _read_json(path)
            reports.append(
                {
                    "name": path.name,
                    "generated_at": report.get("generated_at"),
                    "source_file": report.get("source_file"),
                    "summary": report.get("summary", {}),
                    "size": path.stat().st_size,
                }
            )
        except (OSError, ValueError, json.JSONDecodeError):
            logger.warning("跳过无法读取的报告：%s", path.name)
    return reports


def load_report(name: str) -> dict[str, Any]:
    return _read_json(safe_named_file(RESULTS_DIR, name, {".json"}))


def _manual_review_path(report_name: str) -> Path:
    report_path = safe_named_file(RESULTS_DIR, report_name, {".json"})
    return HUMAN_REVIEWS_DIR / f"{report_path.stem}_人工复核.json"


def load_manual_reviews(
    report_name: str,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report = report or load_report(report_name)
    path = _manual_review_path(report_name)
    empty = {
        "report_file": report_name,
        "report_generated_at": report.get("generated_at"),
        "updated_at": None,
        "items": {},
    }
    if not path.is_file():
        return empty
    try:
        saved = _read_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return empty
    if saved.get("report_generated_at") != report.get("generated_at"):
        return empty
    if not isinstance(saved.get("items"), dict):
        return empty
    return saved


def save_manual_review(payload: dict[str, Any]) -> dict[str, Any]:
    report_name = str(payload.get("report") or "")
    result_id = str(payload.get("result_id") or "")
    state = str(payload.get("state") or "PENDING").upper()
    final_status = payload.get("final_status")
    notes = str(payload.get("notes") or "").strip()
    suggestion = str(payload.get("suggestion") or "").strip()

    report = load_report(report_name)
    valid_ids = {
        item.get("result_id")
        for item in report.get("results", [])
        if isinstance(item, dict)
    }
    if result_id not in valid_ids:
        raise ValueError("审查点不存在")
    if state not in REVIEW_STATES:
        raise ValueError("人工复核状态不合法")
    if state == "MODIFIED" and final_status not in FINAL_STATUSES:
        raise ValueError("修改结论时必须选择最终状态")

    reviews = load_manual_reviews(report_name, report)
    reviews["updated_at"] = _now()
    reviews["items"][result_id] = {
        "state": state,
        "final_status": final_status if state == "MODIFIED" else None,
        "notes": notes,
        "suggestion": suggestion,
        "reviewed_at": _now(),
    }
    _write_json_atomic(_manual_review_path(report_name), reviews)
    return reviews


def merge_human_reviews(
    report: dict[str, Any],
    reviews: dict[str, Any],
) -> dict[str, Any]:
    """生成导出视图；不会修改 AI 原始报告。"""
    merged = copy.deepcopy(report)
    review_items = reviews.get("items", {})
    counts = {"PENDING": 0, "CONFIRMED": 0, "MODIFIED": 0}

    for item in merged.get("results", []):
        result_id = item.get("result_id")
        manual = review_items.get(result_id) or {
            "state": "PENDING",
            "final_status": None,
            "notes": "",
            "suggestion": "",
            "reviewed_at": None,
        }
        state = manual.get("state", "PENDING")
        counts[state] = counts.get(state, 0) + 1
        ai_decision = item.get("final_decision") or {}
        effective_status = (
            manual.get("final_status")
            if state == "MODIFIED"
            else ai_decision.get("status", item.get("final_status"))
        )
        effective_suggestion = (
            manual.get("suggestion")
            or (ai_decision.get("suggestion") or {}).get("content")
        )
        item["human_review"] = manual
        item["effective_decision"] = {
            "status": effective_status,
            "status_label": STATUS_LABELS.get(
                effective_status,
                effective_status,
            ),
            "decision_source": (
                "HUMAN_MODIFIED"
                if state == "MODIFIED"
                else "HUMAN_CONFIRMED"
                if state == "CONFIRMED"
                else ai_decision.get("decision_source", "AI")
            ),
            "notes": manual.get("notes") or "",
            "suggestion": effective_suggestion,
        }

    merged["human_review_summary"] = {
        **counts,
        "updated_at": reviews.get("updated_at"),
    }
    return merged


def _plain(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "；".join(str(item) for item in value if item)
    return str(value)


def report_to_markdown(report: dict[str, Any]) -> str:
    source_name = Path(str(report.get("source_file", "合同"))).name
    summary = report.get("summary", {})
    human_summary = report.get("human_review_summary", {})
    lines = [
        f"# {source_name} 合规审查报告",
        "",
        f"- 生成时间：{report.get('generated_at', '')}",
        f"- 条款数：{summary.get('clause_count', 0)}",
        f"- 审查点：{summary.get('review_point_count', 0)}",
        f"- AI 最终状态：{summary.get('final_statuses', {})}",
        (
            "- 人工复核："
            f"已确认 {human_summary.get('CONFIRMED', 0)}，"
            f"已修改 {human_summary.get('MODIFIED', 0)}，"
            f"待处理 {human_summary.get('PENDING', 0)}"
        ),
        "",
        "> 本报告由 AI 辅助生成，仅供合同初步筛查，不能替代正式法律意见。",
        "",
    ]
    for index, item in enumerate(report.get("results", []), 1):
        clause = item.get("clause") or {}
        point = item.get("review_point") or {}
        risk_result = item.get("risk_result") or {}
        review_change = item.get("review_change") or {}
        effective = item.get("effective_decision") or {}
        evidence = risk_result.get("evidence") or []
        lines.extend(
            [
                f"## {index}. {_plain(point.get('point'))}",
                "",
                f"- 位置：{_plain(clause.get('article_no'))} "
                f"{_plain(clause.get('article_title'))} "
                f"{_plain(clause.get('clause_no'))}".strip(),
                f"- AI 复核前：{STATUS_LABELS.get(risk_result.get('status'), risk_result.get('status'))}",
                f"- AI 复核后：{STATUS_LABELS.get(item.get('final_status'), item.get('final_status'))}",
                f"- 人工生效结论：{_plain(effective.get('status_label'))}",
                f"- 人工意见：{_plain(effective.get('notes')) or '未填写'}",
                "",
                "### 条款原文",
                "",
                _plain(clause.get("raw_content")),
                "",
                "### 分析与依据",
                "",
                _plain(
                    effective.get("notes")
                    or review_change.get("explanation")
                    or risk_result.get("reason")
                ),
            ]
        )
        for evidence_item in evidence:
            lines.append(
                f"- {evidence_item.get('article', '')}："
                f"{evidence_item.get('reason', '')}"
            )
        lines.extend(
            [
                "",
                "### 建议",
                "",
                _plain(effective.get("suggestion"))
                or "暂无建议，建议人工确认。",
                "",
            ]
        )
    return "\n".join(lines)


def report_to_html(report: dict[str, Any]) -> str:
    """生成可由浏览器打印为 PDF 的独立 HTML 报告。"""
    markdown_like = report_to_markdown(report)
    blocks: list[str] = []
    for line in markdown_like.splitlines():
        safe = html.escape(line)
        if line.startswith("# "):
            blocks.append(f"<h1>{safe[2:]}</h1>")
        elif line.startswith("## "):
            blocks.append(f"<h2>{safe[3:]}</h2>")
        elif line.startswith("### "):
            blocks.append(f"<h3>{safe[4:]}</h3>")
        elif line.startswith("- "):
            blocks.append(f'<div class="meta">{safe[2:]}</div>')
        elif line.startswith("> "):
            blocks.append(f"<aside>{safe[2:]}</aside>")
        elif line:
            blocks.append(f"<p>{safe}</p>")
    body = "\n".join(blocks)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>合同合规审查报告</title>
  <style>
    body {{ max-width: 900px; margin: 40px auto; padding: 0 24px;
            color: #17222f; font: 15px/1.7 "Microsoft YaHei", sans-serif; }}
    h1 {{ border-bottom: 3px solid #163c4a; padding-bottom: 16px; }}
    h2 {{ margin-top: 36px; padding: 10px 14px; background: #eef5f3;
          border-left: 4px solid #16836d; page-break-after: avoid; }}
    h3 {{ margin-bottom: 6px; color: #315362; }}
    p {{ white-space: pre-wrap; }}
    .meta {{ color: #526472; margin: 3px 0; }}
    aside {{ margin: 22px 0; padding: 12px 16px; background: #fff7dd;
             border-left: 4px solid #d29c2f; }}
    .actions {{ position: fixed; top: 18px; right: 18px; }}
    button {{ border: 0; border-radius: 8px; padding: 10px 16px;
              background: #163c4a; color: white; cursor: pointer; }}
    @media print {{
      body {{ margin: 0 auto; }}
      .actions {{ display: none; }}
      h2 {{ break-before: auto; }}
    }}
  </style>
</head>
<body>
  <div class="actions"><button onclick="window.print()">打印 / 保存为 PDF</button></div>
  {body}
</body>
</html>"""


__all__ = [
    "FRONTEND_DIR",
    "HUMAN_REVIEWS_DIR",
    "RESULTS_DIR",
    "TEST_DOCS_DIR",
    "build_clause_summaries",
    "build_final_decision",
    "build_review_change",
    "default_output_path",
    "list_contracts",
    "list_reports",
    "load_manual_reviews",
    "load_report",
    "merge_human_reviews",
    "model_dump",
    "report_to_html",
    "report_to_markdown",
    "safe_named_file",
    "save_manual_review",
    "serialize_retrieval_result",
    "validate_runtime",
]
