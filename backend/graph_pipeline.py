"""基于 LangGraph 的可检查点、可恢复合同审查流水线。"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import traceback
import uuid
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .agents.decomposer import DecomposedPoint, create_decomposer
from .agents.dispatcher import ClauseItem, ContractDispatcher
from .agents.retriever_agent import (
    RetrievalResult,
    create_hybrid_retriever,
)
from .agents.reviewer_agent import ReviewerAgent, create_reviewer_agent
from .agents.risk_agent import create_risk_agent
from .analysis.schema import ReviewResult, RiskResult
from .config.settings import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DB_PATH,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL,
    EMBEDDING_USE_FP16,
)
from .agents.state import ComplianceState, stage_completion
from .ingestion.doc_parser import ContentRegion, DocParser
from .ingestion.embedder import LawEmbedder
from .reporting import (
    build_clause_summaries,
    build_final_decision,
    build_review_change,
    default_output_path,
    model_dump,
    serialize_retrieval_result,
    validate_runtime,
)


logger = logging.getLogger("compliance_graph")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "checkpoints"
DEFAULT_CHECKPOINT_DB = CHECKPOINT_DIR / "compliance.sqlite3"
DEFAULT_JOBS_DIR = CHECKPOINT_DIR / "jobs"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@lru_cache(maxsize=2)
def _retriever_for_device(device: str):
    """同一进程复用嵌入模型、向量缓存、BM25索引和reranker。"""
    embedder = LawEmbedder(
        chroma_path=CHROMA_DB_PATH,
        collection_name=CHROMA_COLLECTION_NAME,
        model_name=EMBEDDING_MODEL,
        device=device,
        use_fp16=EMBEDDING_USE_FP16 and device != "cpu",
    )
    return create_hybrid_retriever(embedder)


def _parse_node(state: ComplianceState) -> dict[str, Any]:
    started = time.perf_counter()
    contract_path = Path(state["contract_file"])
    logger.info("[1/6] 解析合同")
    regions = DocParser(
        use_mineru=bool(state.get("use_mineru", True))
    ).parse(str(contract_path))
    if not regions:
        raise RuntimeError("文档解析完成，但没有提取到任何内容区域。")
    return {
        "regions": [asdict(region) for region in regions],
        **stage_completion("doc_parser", time.perf_counter() - started),
    }


def _dispatch_node(state: ComplianceState) -> dict[str, Any]:
    started = time.perf_counter()
    logger.info("[2/6] 拆分条款")
    regions = [ContentRegion(**item) for item in state["regions"]]
    contract_path = Path(state["contract_file"])
    clauses = ContractDispatcher().dispatch(
        regions,
        doc_name=contract_path.stem,
    )
    if not clauses:
        raise RuntimeError("条款拆分完成，但没有识别到任何合同条款。")
    return {
        "clauses": [clause.to_dict() for clause in clauses],
        **stage_completion("dispatcher", time.perf_counter() - started),
    }


def _decompose_node(state: ComplianceState) -> dict[str, Any]:
    started = time.perf_counter()
    logger.info("[3/6] 提取审查点")
    clauses = [ClauseItem(**item) for item in state["clauses"]]
    points = create_decomposer().decompose_all(clauses)
    if not points:
        raise RuntimeError(
            "没有生成审查点。请检查 API 返回、日志以及合同解析结果。"
        )
    return {
        "review_points": [model_dump(point) for point in points],
        **stage_completion("decomposer", time.perf_counter() - started),
    }


def _retrieve_node(state: ComplianceState) -> dict[str, Any]:
    started = time.perf_counter()
    logger.info("[4/6] 检索关联法条")
    points = [
        DecomposedPoint(**item) for item in state["review_points"]
    ]
    retriever = _retriever_for_device(
        str(state.get("device") or EMBEDDING_DEVICE)
    )
    retrieval_results = retriever.retrieve_for_points(points)
    if not retrieval_results:
        raise RuntimeError("法条检索没有生成任何结果。")
    return {
        "retrieval_results": [
            serialize_retrieval_result(item)
            for item in retrieval_results
        ],
        **stage_completion("retriever", time.perf_counter() - started),
    }


def _risk_node(state: ComplianceState) -> dict[str, Any]:
    started = time.perf_counter()
    logger.info("[5/6] 分析法律风险")
    clauses = [ClauseItem(**item) for item in state["clauses"]]
    retrieval_results = [
        RetrievalResult(**item) for item in state["retrieval_results"]
    ]
    clause_map = {clause.clause_id: clause.text for clause in clauses}
    risk_results = create_risk_agent().analyze_all(
        retrieval_results,
        clause_map,
    )
    if not risk_results:
        raise RuntimeError("RiskAgent 没有生成任何风险结论。")
    return {
        "risk_results": [model_dump(item) for item in risk_results],
        **stage_completion("risk_agent", time.perf_counter() - started),
    }


def _route_after_risk(state: ComplianceState) -> str:
    if any(
        ReviewerAgent.needs_review(item)
        for item in state.get("risk_results") or []
    ):
        return "review"
    return "finalize"


def _review_node(state: ComplianceState) -> dict[str, Any]:
    started = time.perf_counter()
    logger.info("[6/6] 复核风险结论")
    risk_results = [RiskResult(**item) for item in state["risk_results"]]
    retriever = _retriever_for_device(
        str(state.get("device") or EMBEDDING_DEVICE)
    )
    reviewer = create_reviewer_agent(
        retriever=retriever,
        enable_web_search=bool(state.get("enable_web_search", True)),
    )
    review_results = reviewer.review_all(risk_results)
    return {
        "review_results": [model_dump(item) for item in review_results],
        **stage_completion(
            "reviewer_agent",
            time.perf_counter() - started,
        ),
    }


def _finalize_node(state: ComplianceState) -> dict[str, Any]:
    contract_path = Path(state["contract_file"])
    result_path = Path(state["output_file"])
    regions = [ContentRegion(**item) for item in state["regions"]]
    clauses = [ClauseItem(**item) for item in state["clauses"]]
    points = [
        DecomposedPoint(**item) for item in state["review_points"]
    ]
    retrieval_results = [
        RetrievalResult(**item) for item in state["retrieval_results"]
    ]
    risk_results = [RiskResult(**item) for item in state["risk_results"]]
    review_results = [
        ReviewResult(**item)
        for item in state.get("review_results") or []
    ]

    clause_by_id = {clause.clause_id: clause for clause in clauses}
    point_by_key = {
        (point.source_clause_id, point.legal_query): point
        for point in points
    }
    retrieval_by_key = {
        (item.source_clause_id, item.legal_query): item
        for item in retrieval_results
    }
    review_by_key = {
        (review.clause_id, review.legal_query): review
        for review in review_results
    }

    items: list[dict[str, Any]] = []
    final_statuses: Counter[str] = Counter()
    change_counts: Counter[str] = Counter()
    status_transitions: Counter[str] = Counter()
    for index, risk in enumerate(risk_results, 1):
        key = (risk.clause_id, risk.legal_query)
        clause = clause_by_id.get(risk.clause_id)
        point = point_by_key.get(key)
        retrieval = retrieval_by_key.get(key)
        review = review_by_key.get(key)
        final_status = review.final_status if review else risk.status
        final_statuses[final_status] += 1
        review_change = build_review_change(risk, review)
        final_decision = build_final_decision(risk, review)
        change_counts[review_change["change_type"]] += 1
        status_transitions[f"{risk.status} -> {final_status}"] += 1
        items.append(
            {
                "result_id": f"result_{index:04d}",
                "clause": model_dump(clause) if clause else None,
                "review_point": model_dump(point) if point else None,
                "retrieval_result": serialize_retrieval_result(retrieval),
                "risk_result": model_dump(risk),
                "review_result": model_dump(review) if review else None,
                "review_required": ReviewerAgent.needs_review(
                    model_dump(risk)
                ),
                "final_status": final_status,
                "final_risk": (
                    model_dump(review.final_risk)
                    if review and review.final_risk
                    else None
                ) if review else (
                    model_dump(risk.risk) if risk.risk else None
                ),
                "review_change": review_change,
                "final_decision": final_decision,
            }
        )

    risk_statuses = Counter(result.status for result in risk_results)
    verdicts = Counter(result.verdict for result in review_results)
    durations = dict(state.get("stage_durations") or {})
    report: dict[str, Any] = {
        "report_version": "2.2",
        "pipeline_engine": "langgraph",
        "checkpoint_thread_id": state.get("thread_id"),
        "generated_at": _now(),
        "source_file": str(contract_path),
        "summary": {
            "region_count": len(regions),
            "clause_count": len(clauses),
            "review_point_count": len(points),
            "retrieval_result_count": len(retrieval_results),
            "risk_result_count": len(risk_results),
            "review_result_count": len(review_results),
            "review_skipped_count": len(risk_results) - len(review_results),
            "risk_statuses": dict(risk_statuses),
            "final_statuses": dict(final_statuses),
            "review_verdicts": dict(verdicts),
            "review_change_types": dict(change_counts),
            "status_transitions": dict(status_transitions),
            "requires_external_search": sum(
                1
                for result in review_results
                if result.requires_external_search
            ),
            "external_search_attempted": sum(
                1
                for result in review_results
                if result.external_search_attempted
            ),
        },
        "timing_seconds": {
            **durations,
            "total": round(sum(durations.values()), 3),
        },
        "clause_summaries": build_clause_summaries(items),
        "results": items,
        "output_file": str(result_path),
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = result_path.with_suffix(result_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(result_path)
    logger.info("审查完成，结果已写入：%s", result_path)
    return {
        "report": report,
        **stage_completion("finalize", 0.0),
    }


NODE_FUNCTIONS: dict[str, Callable[[ComplianceState], dict[str, Any]]] = {
    "parse": _parse_node,
    "dispatch": _dispatch_node,
    "decompose": _decompose_node,
    "retrieve": _retrieve_node,
    "risk": _risk_node,
    "review": _review_node,
    "finalize": _finalize_node,
}


def build_compliance_graph(
    checkpointer: Any,
    *,
    node_overrides: dict[
        str, Callable[[ComplianceState], dict[str, Any]]
    ] | None = None,
):
    """构建状态图；node_overrides 仅用于无API的路由/恢复测试。"""
    nodes = {**NODE_FUNCTIONS, **(node_overrides or {})}
    graph = StateGraph(ComplianceState)
    for name, function in nodes.items():
        graph.add_node(name, function)
    graph.add_edge(START, "parse")
    graph.add_edge("parse", "dispatch")
    graph.add_edge("dispatch", "decompose")
    graph.add_edge("decompose", "retrieve")
    graph.add_edge("retrieve", "risk")
    graph.add_conditional_edges(
        "risk",
        _route_after_risk,
        {"review": "review", "finalize": "finalize"},
    )
    graph.add_edge("review", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(
        checkpointer=checkpointer,
        name="compliance-review",
    )


def prepare_initial_state(
    contract_file: str | Path,
    output_file: str | Path | None = None,
    *,
    use_mineru: bool = True,
    enable_web_search: bool = True,
    device: str = EMBEDDING_DEVICE,
) -> ComplianceState:
    contract_path = Path(contract_file).expanduser().resolve()
    result_path = (
        Path(output_file).expanduser().resolve()
        if output_file
        else default_output_path(contract_path)
    )
    if result_path == contract_path:
        raise ValueError("输出路径不能与合同文件相同")
    if device not in {"cuda", "cpu"}:
        raise ValueError("device 只能是 cuda 或 cpu")
    validate_runtime(contract_path)
    return {
        "contract_file": str(contract_path),
        "output_file": str(result_path),
        "use_mineru": use_mineru,
        "enable_web_search": enable_web_search,
        "device": device,
        "stage_durations": {},
        "completed_stages": [],
        "review_results": [],
    }


STAGE_INFO = {
    "parse": (1, "解析合同"),
    "dispatch": (2, "拆分条款"),
    "decompose": (3, "提取审查点"),
    "retrieve": (4, "检索关联法条"),
    "risk": (5, "分析法律风险"),
    "review": (6, "复核风险结论"),
    "finalize": (6, "生成报告"),
}


class CheckpointedPipeline:
    """线程任务管理 + LangGraph SQLite checkpoint。"""

    def __init__(
        self,
        checkpoint_db: str | Path = DEFAULT_CHECKPOINT_DB,
        jobs_dir: str | Path = DEFAULT_JOBS_DIR,
        *,
        graph: Any | None = None,
    ) -> None:
        self.checkpoint_db = Path(checkpoint_db)
        self.jobs_dir = Path(jobs_dir)
        self.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(
            self.checkpoint_db,
            check_same_thread=False,
        )
        self.checkpointer = SqliteSaver(self.connection)
        self.graph = graph or build_compliance_graph(self.checkpointer)
        self.lock = threading.Lock()
        self.active_job_id: str | None = None
        self._mark_abandoned_jobs_interrupted()

    def _job_path(self, job_id: str) -> Path:
        if not job_id or any(
            character not in "0123456789abcdef-" for character in job_id
        ):
            raise ValueError("job_id 不合法")
        return self.jobs_dir / f"{job_id}.json"

    def _read_job(self, job_id: str) -> dict[str, Any]:
        path = self._job_path(job_id)
        if not path.is_file():
            raise KeyError(job_id)
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("任务记录格式错误")
        return value

    def _write_job(self, job: dict[str, Any]) -> None:
        path = self._job_path(str(job["job_id"]))
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(job, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)

    def _mark_abandoned_jobs_interrupted(self) -> None:
        for path in self.jobs_dir.glob("*.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if job.get("status") != "RUNNING":
                continue
            job["status"] = "INTERRUPTED"
            job["resumable"] = True
            job["error"] = "服务进程在任务完成前退出，可从最近检查点恢复。"
            job["updated_at"] = _now()
            self._write_job(job)

    @staticmethod
    def _public_job(job: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in job.items()
            if key != "initial_state"
        }

    def snapshot(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            return self._public_job(self._read_job(job_id))

    def list_jobs(self) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        for path in self.jobs_dir.glob("*.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
                jobs.append(self._public_job(job))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
        return sorted(
            jobs,
            key=lambda item: str(item.get("created_at") or ""),
            reverse=True,
        )

    def start(
        self,
        contract_file: str | Path,
        output_file: str | Path | None = None,
        *,
        use_mineru: bool = True,
        enable_web_search: bool = True,
        device: str = EMBEDDING_DEVICE,
    ) -> dict[str, Any]:
        initial_state = prepare_initial_state(
            contract_file,
            output_file,
            use_mineru=use_mineru,
            enable_web_search=enable_web_search,
            device=device,
        )
        with self.lock:
            if self.active_job_id is not None:
                raise RuntimeError("已有检查点任务正在运行")
            job_id = uuid.uuid4().hex
            initial_state["thread_id"] = job_id
            job = {
                "job_id": job_id,
                "thread_id": job_id,
                "status": "QUEUED",
                "contract": Path(initial_state["contract_file"]).name,
                "stage": 0,
                "stage_label": "等待执行",
                "last_node": None,
                "created_at": _now(),
                "updated_at": _now(),
                "finished_at": None,
                "report": None,
                "output_file": initial_state["output_file"],
                "error": None,
                "resumable": False,
                "completed_stages": [],
                "logs": [],
                "initial_state": initial_state,
            }
            self._write_job(job)
            self.active_job_id = job_id
        threading.Thread(
            target=self._execute,
            args=(job_id, initial_state),
            daemon=True,
        ).start()
        return self.snapshot(job_id)

    def resume(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            if self.active_job_id is not None:
                raise RuntimeError("已有检查点任务正在运行")
            job = self._read_job(job_id)
            if job.get("status") not in {"FAILED", "INTERRUPTED"}:
                raise ValueError("只有失败或中断的任务可以恢复")
            config = {"configurable": {"thread_id": job_id}}
            checkpoint = self.graph.get_state(config)
            if not checkpoint.next:
                raise ValueError("该任务没有可恢复的未完成节点")
            job["status"] = "QUEUED"
            job["stage_label"] = "等待恢复"
            job["updated_at"] = _now()
            job["finished_at"] = None
            job["error"] = None
            job["resumable"] = False
            job["logs"] = list(job.get("logs") or []) + [
                f"{_now()} | 从检查点恢复任务"
            ]
            self._write_job(job)
            self.active_job_id = job_id
        threading.Thread(
            target=self._execute,
            args=(job_id, None),
            daemon=True,
        ).start()
        return self.snapshot(job_id)

    def _execute(
        self,
        job_id: str,
        initial_state: ComplianceState | None,
    ) -> None:
        config = {"configurable": {"thread_id": job_id}}
        try:
            with self.lock:
                job = self._read_job(job_id)
                job["status"] = "RUNNING"
                job["stage_label"] = (
                    "恢复执行" if initial_state is None else "开始执行"
                )
                job["updated_at"] = _now()
                self._write_job(job)

            for update in self.graph.stream(
                initial_state,
                config,
                stream_mode="updates",
            ):
                node_name = next(iter(update), "")
                stage, label = STAGE_INFO.get(
                    node_name,
                    (0, node_name or "执行中"),
                )
                checkpoint = self.graph.get_state(config)
                completed = list(
                    checkpoint.values.get("completed_stages") or []
                )
                with self.lock:
                    job = self._read_job(job_id)
                    job["stage"] = stage
                    job["stage_label"] = label
                    job["last_node"] = node_name
                    job["completed_stages"] = completed
                    job["updated_at"] = _now()
                    job["logs"] = (
                        list(job.get("logs") or [])
                        + [f"{_now()} | 完成节点：{node_name}"]
                    )[-100:]
                    self._write_job(job)

            checkpoint = self.graph.get_state(config)
            report = checkpoint.values.get("report") or {}
            with self.lock:
                job = self._read_job(job_id)
                job["status"] = "COMPLETED"
                job["stage"] = 6
                job["stage_label"] = "审查完成"
                job["finished_at"] = _now()
                job["updated_at"] = _now()
                job["report"] = Path(
                    str(report.get("output_file") or job["output_file"])
                ).name
                job["error"] = None
                job["resumable"] = False
                self._write_job(job)
        except Exception as exc:
            checkpoint = self.graph.get_state(config)
            next_node = checkpoint.next[0] if checkpoint.next else None
            with self.lock:
                job = self._read_job(job_id)
                job["status"] = "FAILED"
                job["stage_label"] = (
                    f"失败于 {next_node}" if next_node else "任务失败"
                )
                job["updated_at"] = _now()
                job["finished_at"] = _now()
                job["error"] = f"{type(exc).__name__}: {exc}"
                job["resumable"] = bool(checkpoint.next)
                job["logs"] = (
                    list(job.get("logs") or [])
                    + [traceback.format_exc()]
                )[-100:]
                self._write_job(job)
            logger.exception("检查点任务失败 [%s]", job_id)
        finally:
            with self.lock:
                if self.active_job_id == job_id:
                    self.active_job_id = None


_DEFAULT_PIPELINE: CheckpointedPipeline | None = None
_DEFAULT_PIPELINE_LOCK = threading.Lock()


def get_checkpointed_pipeline() -> CheckpointedPipeline:
    global _DEFAULT_PIPELINE
    with _DEFAULT_PIPELINE_LOCK:
        if _DEFAULT_PIPELINE is None:
            _DEFAULT_PIPELINE = CheckpointedPipeline()
        return _DEFAULT_PIPELINE
