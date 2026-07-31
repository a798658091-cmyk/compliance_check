"""
条款分解器：将同一"条"下的款批量送入 LLM，提取可审查的
法律风险点 + 检索用法律化措辞，多"条"并行发出调用。

管道位置:
  dispatcher (ClauseItem 列表)
       │
       ▼
  decomposer (按条分组 → LLM 批量调用 → 审查点列表)
       │
       ▼
  retriever_agent (每个 legal_query 去向量库检索法条)

设计要点:
  - 按"条"分组，同一"条"下的款作为一个 batch
  - batch 超 5 款则拆分，防止单次 LLM 调用信息过载
  - 用 ThreadPoolExecutor 并行调用，不阻塞
  - 不用深度思考（reasoning），speed > depth
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from pydantic import BaseModel, Field

try:
    from .prompts import DECOMPOSER_SYSTEM, build_decomposer_user_prompt
except ImportError:
    from agents.prompts import DECOMPOSER_SYSTEM, build_decomposer_user_prompt

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Pydantic Schema（直接定义在 decomposer 中）
# ══════════════════════════════════════════════════════════

class DecomposedPoint(BaseModel):
    """
    单个审查点 —— LLM 从合同条款中提取的可审查法律问题。

    Attributes:
        point:            风险点简述
        source_clause_id: 来源条款 ID
        legal_query:      主检索措辞（必须有）
        query_variants:   扩展检索措辞（0-3 个），多角度覆盖法律术语
        concept_tag:       概念标签
    """
    point: str = Field(description="风险点简述，用合同中的具体措辞")
    source_clause_id: str = Field(description="来源条款 ID，必须精确指向原文位置")
    legal_query: str = Field(description="主要法律化检索措辞")
    query_variants: list[str] = Field(
        default_factory=list,
        description="扩展检索措辞列表（0-3个）。仅当概念在法律中可能有多种表述时才生成，"
                    "每一条从不同角度描述同一核心法律问题。如'履约保证金'可扩展为"
                    "['押金返还义务', '租赁合同金钱担保', '保证金与定金区别']",
    )
    concept_tag: str = Field(description="概念标签，5-15字，如 '违约金' '单方解除权'")


class BatchDecomposition(BaseModel):
    """单批 LLM 调用返回的审查点列表"""
    points: List[DecomposedPoint] = Field(
        description="从本批条款中提取的所有审查点，按条款顺序排列"
    )


# ══════════════════════════════════════════════════════════
# 供 LLM structured output 使用的 JSON Schema
# ══════════════════════════════════════════════════════════

def _build_output_schema() -> dict:
    """
    从 BatchDecomposition 构建 OpenAI json_schema 兼容的 schema。

    Pydantic 生成的 schema 含 $defs，需要展开为 flat schema
    才能兼容 OpenAI / DeepSeek 的 strict 模式。
    """
    raw = BatchDecomposition.model_json_schema()
    defs = raw.get("$defs", {})

    def _expand(ref_path: str) -> dict:
        """展开 $ref 引用"""
        name = ref_path.split("/")[-1]
        return defs.get(name, {})

    point_props = _expand("#/$defs/DecomposedPoint").get("properties", {})
    point_required = _expand("#/$defs/DecomposedPoint").get("required", [])

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "batch_decomposition",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "points": {
                        "type": "array",
                        "description": "从本批条款中提取的所有审查点",
                        "items": {
                            "type": "object",
                            "properties": {
                                "point": point_props.get("point", {"type": "string"}),
                                "source_clause_id": point_props.get("source_clause_id", {"type": "string"}),
                                "legal_query": point_props.get("legal_query", {"type": "string"}),
                                "query_variants": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "扩展检索措辞，0-3个",
                                },
                                "concept_tag": point_props.get("concept_tag", {"type": "string"}),
                            },
                            "required": ["point", "source_clause_id", "legal_query", "concept_tag"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["points"],
                "additionalProperties": False,
            },
        },
    }


# ══════════════════════════════════════════════════════════
# Clause Classifier（条款是否需要审查）
# ══════════════════════════════════════════════════════════

class ClauseVerdict(BaseModel):
    """单条条款的分类结果"""
    clause_id: str = Field(description="条款ID")
    need_review: bool = Field(description="是否需要法律合规审查")
    reason: str = Field(description="简要理由")


class BatchVerdict(BaseModel):
    """批量分类结果"""
    verdicts: list[ClauseVerdict] = Field(description="每条条款的分类结果")


# ══════════════════════════════════════════════════════════
# ClauseDecomposer
# ══════════════════════════════════════════════════════════

@dataclass
class _Batch:
    """内部结构：一批待处理的条款"""
    article_no: str
    article_title: str
    batch_index: int  # 本条内的批次序号（0-based）
    clauses: list


class ClauseDecomposer:
    """
    条款分解器。

    用法:
        import anthropic
        client = anthropic.Anthropic()

        def my_llm(sys_prompt, user_prompt):
            return client.messages.create(
                model="claude-sonnet-5",
                max_tokens=4096,
                temperature=0.1,
                system=sys_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )

        decomposer = ClauseDecomposer(llm_call=my_llm, max_batch_size=5)
        points = decomposer.decompose_all(clauses)
    """

    def __init__(
        self,
        llm_call: Callable,
        max_batch_size: int = 5,
        max_workers: int = 6,
    ):
        """
        Args:
            llm_call:        LLM 调用函数，签名为
                             (system_prompt, user_prompt) -> str (JSON 响应文本)
            max_batch_size:  单次 LLM 调用最多处理多少款（超过则拆分）
            max_workers:     并行线程数上限
        """
        self.llm_call = llm_call
        self.max_batch_size = max_batch_size
        self.max_workers = max_workers

    # ─── 分组 ──────────────────────────────────────────

    @staticmethod
    def group_by_article(clauses: list) -> Dict[str, list]:
        """
        按 article_no 分组，保持原有顺序。

        前导条款（article_no 为空）单独成组，key 为 "__preamble__"。
        """
        groups: Dict[str, list] = {}
        for c in clauses:
            key = c.article_no if c.article_no else "__preamble__"
            groups.setdefault(key, []).append(c)
        return groups

    # ─── 分批 ──────────────────────────────────────────

    def _make_batches(self, clauses: list) -> List[_Batch]:
        """将 ClauseItem 列表分组 → 分批"""
        batches: List[_Batch] = []
        groups = self.group_by_article(clauses)

        for article_no, group_clauses in groups.items():
            # 取第一条的 article_title 作为本条批次的标题
            article_title = group_clauses[0].article_title if group_clauses else ""

            # 超过 max_batch_size 则拆分
            for i in range(0, len(group_clauses), self.max_batch_size):
                batch_slice = group_clauses[i:i + self.max_batch_size]
                batch_index = i // self.max_batch_size
                batches.append(_Batch(
                    article_no=article_no,
                    article_title=article_title,
                    batch_index=batch_index,
                    clauses=batch_slice,
                ))

        return batches

    # ─── LLM 调用 ──────────────────────────────────────

    def _call_llm_for_batch(self, batch: _Batch) -> List[DecomposedPoint]:
        """
        对单批条款发起 LLM 调用，解析返回为 DecomposedPoint 列表。

        出错时（网络、解析失败）返回空列表，不阻断其他批次。
        """
        article_label = batch.article_no
        if batch.batch_index > 0:
            article_label += f" (第{batch.batch_index + 1}批)"

        logger.info(
            "→ LLM: %s (%d 款)", article_label, len(batch.clauses),
        )

        try:
            user_prompt = build_decomposer_user_prompt(
                batch.article_no, batch.article_title, batch.clauses,
            )
            raw_response = self.llm_call(DECOMPOSER_SYSTEM, user_prompt)
            data = self._parse_response(raw_response, article_label)

            # 验证并过滤
            valid_ids = {c.clause_id for c in batch.clauses}
            points = []
            for item in data.get("points", []):
                try:
                    dp = DecomposedPoint(**item)
                    # source_clause_id 必须在本次 batch 中
                    if dp.source_clause_id in valid_ids:
                        points.append(dp)
                    else:
                        logger.warning(
                            "   ⚠ 跳过无效 source_clause_id: %s", dp.source_clause_id,
                        )
                except Exception as e:
                    logger.warning("   ⚠ 跳过无效审查点: %s", e)

            logger.info("   ← %s: %d 个审查点", article_label, len(points))
            return points

        except Exception as e:
            logger.error("   ✗ %s 失败: %s", article_label, e)
            return []

    @staticmethod
    def _parse_response(raw: str, label: str) -> dict:
        """解析 LLM 返回的 JSON"""
        # 去除可能的 markdown 代码块包裹
        text = raw.strip()
        if text.startswith("```"):
            # 找到第一个换行后的内容，去掉结尾的 ```
            lines = text.split("\n")
            text = "\n".join(lines[1:]) if len(lines) > 1 else text
            if text.endswith("```"):
                text = text[:-3]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # 有些模型返回的 JSON 中可能有注释或尾部逗号
            logger.warning("   JSON 解析失败，尝试修复: %s...", text[:100])
            # 简单修复：尝试找到第一个 { 和最后一个 }
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                return json.loads(text[start:end + 1])
            raise

    # ─── 主入口 ─────────────────────────────────────────

    # ─── 分类（过滤纯信息条款）────────────────────────

    def classify_clauses(self, clauses: list) -> list:
        """
        批量分类：判断每条条款是否需要审查。

        返回过滤后的条款列表（need_review=True 的）。纯信息性条款
        （签章/地址/银行账号等）在此阶段直接丢弃，不进入 Query Generator。
        """
        if not clauses:
            return clauses

        try:
            from .prompts import CLAUSE_CLASSIFIER_SYSTEM, build_classifier_user_prompt
        except ImportError:
            from agents.prompts import CLAUSE_CLASSIFIER_SYSTEM, build_classifier_user_prompt

        user_prompt = build_classifier_user_prompt(clauses)
        raw = self.llm_call(CLAUSE_CLASSIFIER_SYSTEM, user_prompt)
        data = self._parse_response(raw, "classifier")

        verdicts = {}
        for item in data.get("verdicts", []):
            try:
                v = ClauseVerdict(**item)
                verdicts[v.clause_id] = v
            except Exception as e:
                logger.warning("   ⚠ 无效分类结果: %s", e)

        kept = []
        dropped = 0
        for c in clauses:
            v = verdicts.get(c.clause_id)
            if v is None or v.need_review:
                kept.append(c)
            else:
                logger.info("   ⊘ 跳过: %s — %s", c.clause_id, v.reason)
                dropped += 1

        logger.info("Classifier: %d → %d 条需审查 (跳过 %d)", len(clauses), len(kept), dropped)
        return kept

    # ─── 主入口 ─────────────────────────────────────────

    def decompose_all(self, clauses: list) -> List[DecomposedPoint]:
        """
        Classifier → Query Generator → 审查点列表。

        Args:
            clauses: ClauseItem 列表（来自 dispatcher）

        Returns:
            DecomposedPoint 列表
        """
        if not clauses:
            return []

        # 阶段 0: 过滤纯信息性条款
        clauses = self.classify_clauses(clauses)
        if not clauses:
            return []

        batches = self._make_batches(clauses)

        logger.info(
            "Decomposer: %d 条款 → %d 条分组 → %d 批 LLM 调用 (max_batch=%d, workers=%d)",
            len(clauses),
            len(self.group_by_article(clauses)),
            len(batches),
            self.max_batch_size,
            self.max_workers,
        )

        all_points: List[DecomposedPoint] = []

        # 并行执行
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_batch = {
                executor.submit(self._call_llm_for_batch, batch): batch
                for batch in batches
            }

            for future in as_completed(future_to_batch):
                batch = future_to_batch[future]
                try:
                    batch_points = future.result()
                    all_points.extend(batch_points)
                except Exception as e:
                    logger.error(
                        "批次异常: %s[%d] — %s",
                        batch.article_no, batch.batch_index, e,
                    )

        # 去重：同一条款下 legal_query 完全相同的审查点只保留第一个。
        # 理论上规则5已要求同条款各审查点的 legal_query 互不相同，但同一条款
        # 跨批次或同批次内 LLM 仍偶尔会重复生成，导致同一问题被独立检索、
        # 独立判断两次，且因采样波动给出互相矛盾的结论（如一次 NO_RISK
        # 一次 INSUFFICIENT_EVIDENCE），而非证据不足。
        deduped: List[DecomposedPoint] = []
        seen: set[tuple[str, str]] = set()
        dup_count = 0
        for p in all_points:
            key = (p.source_clause_id, p.legal_query)
            if key in seen:
                dup_count += 1
                continue
            seen.add(key)
            deduped.append(p)

        # 按 source_clause_id 排序，保持原文顺序
        deduped.sort(key=lambda p: p.source_clause_id)

        logger.info(
            "Decomposer 完成: %d 批 → %d 个审查点（去重 %d 个重复 legal_query）",
            len(batches), len(deduped), dup_count,
        )
        return deduped


# ══════════════════════════════════════════════════════════
# 便捷工厂：基于 OpenAI SDK + DeepSeek 创建 decomposer
# ══════════════════════════════════════════════════════════

def create_decomposer(
    api_key: str = "",
    base_url: str = "",
    model: str = "deepseek-chat",
    max_tokens: int = 4096,
    temperature: float = 0.1,
    max_batch_size: int = 5,
    max_workers: int = 6,
) -> ClauseDecomposer:
    """
    创建 decomposer 的便捷工厂。

    参数均有默认值，只需设置环境变量 DEEPSEEK_API_KEY 即可直接调用。

    用法:
        decomposer = create_decomposer()
        points = decomposer.decompose_all(clauses)

        # 其他 agent 可能用不同模型/参数:
        # decomposer = create_decomposer(model="deepseek-reasoner", temperature=0.3)
    """
    try:
        from ..config.settings import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL
    except ImportError:
        from config.settings import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL
    from openai import OpenAI

    _api_key = api_key or DEEPSEEK_API_KEY
    _base_url = base_url or DEEPSEEK_BASE_URL

    if not _api_key:
        raise ValueError(
            "未配置 DEEPSEEK_API_KEY。请设置环境变量后重试。"
        )

    client = OpenAI(api_key=_api_key, base_url=_base_url)

    def _call(sys_prompt: str, user_prompt: str) -> str:
        response = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            # json_object: DeepSeek 支持的模式，保证输出合法 JSON
            response_format={"type": "json_object"},
            # 关闭深度思考
            extra_body={"thinking": {"type": "disabled"}},
        )
        return response.choices[0].message.content or ""

    return ClauseDecomposer(
        llm_call=_call,
        max_batch_size=max_batch_size,
        max_workers=max_workers,
    )
