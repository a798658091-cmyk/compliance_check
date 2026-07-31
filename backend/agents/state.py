"""LangGraph 合同审查状态及其 reducer。

大体量业务结果均由单一节点一次性生成，沿用 LangGraph 默认的覆盖语义。
只有阶段耗时和已完成阶段会被多个节点增量更新，因此为这两个字段定义
reducer。这样恢复或重试节点时不会丢失前序进度，也不会重复记录阶段名。
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict


JsonObject = dict[str, Any]


def merge_stage_durations(
    current: dict[str, float] | None,
    update: dict[str, float] | None,
) -> dict[str, float]:
    """合并各节点耗时；同名阶段以最新一次执行耗时为准。"""
    merged = dict(current or {})
    merged.update(update or {})
    return merged


def merge_completed_stages(
    current: list[str] | None,
    update: list[str] | None,
) -> list[str]:
    """按执行顺序合并阶段名，并保证恢复或重试时不产生重复值。"""
    merged: list[str] = []
    seen: set[str] = set()
    for stage in [*(current or []), *(update or [])]:
        if stage in seen:
            continue
        seen.add(stage)
        merged.append(stage)
    return merged


class ComplianceState(TypedDict, total=False):
    """在 LangGraph 节点之间传递、并写入 SQLite checkpoint 的状态。"""

    # 任务配置
    thread_id: str
    contract_file: str
    output_file: str
    use_mineru: bool
    enable_web_search: bool
    device: str

    # 各阶段输出。保存为 JSON 兼容字典，避免 checkpoint 依赖运行时类实例。
    regions: list[JsonObject]
    clauses: list[JsonObject]
    review_points: list[JsonObject]
    retrieval_results: list[JsonObject]
    risk_results: list[JsonObject]
    review_results: list[JsonObject]
    report: JsonObject

    # 由多个节点增量写入的执行元数据。
    stage_durations: Annotated[
        dict[str, float],
        merge_stage_durations,
    ]
    completed_stages: Annotated[
        list[str],
        merge_completed_stages,
    ]


def stage_completion(stage: str, elapsed: float) -> ComplianceState:
    """生成节点完成时的最小状态增量。"""
    return {
        "stage_durations": {stage: round(elapsed, 3)},
        "completed_stages": [stage],
    }


__all__ = [
    "ComplianceState",
    "JsonObject",
    "merge_completed_stages",
    "merge_stage_durations",
    "stage_completion",
]
