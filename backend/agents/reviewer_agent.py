"""
复核 Agent：筛选重点结果 → 复核/本地兜底/联网兜底 → ReviewResult。

管道位置:
  risk_agent (RiskResult[])
       │
       ▼
  reviewer_agent (DIRECT 结论直接旁路；核查 ANALOGY/PRINCIPLE 类推是否
                   成立；对 INSUFFICIENT_EVIDENCE 做本地及联网兜底)
       │
       ▼
  (人工复核 / 下游展示)

兜底策略说明：
  INSUFFICIENT_EVIDENCE 优先用本地宽检索兜底（HybridRetriever.wide_retrieve，
  跳过 score-gap 断崖截断，只按绝对分数过滤），成本低、不涉及外部数据外泄。
  本地兜底后仍无法回答时，可使用 Tavily 检索权威法律站点。联网查询只包含
  Decomposer 生成的 legal_query 和 concept_tag，不发送合同原文。
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional

try:
    from .prompts import REVIEWER_SYSTEM, build_reviewer_user_prompt
    from .web_search import build_legal_search_query
    from ..analysis.schema import ReviewResult
except ImportError:
    from agents.prompts import REVIEWER_SYSTEM, build_reviewer_user_prompt
    from agents.web_search import build_legal_search_query
    from analysis.schema import ReviewResult

logger = logging.getLogger(__name__)


class ReviewerAgent:
    """
    复核 Agent。

    用法:
        agent = ReviewerAgent(llm_call=my_llm, retriever=hybrid_retriever)
        results = agent.review_all(risk_results)
    """

    def __init__(
        self,
        llm_call: Callable,
        retriever=None,
        web_search: Optional[Callable] = None,
        max_workers: int = 6,
    ):
        """
        Args:
            llm_call: (system_prompt, user_prompt) -> str，同 RiskAgent
            retriever: HybridRetriever 实例，提供 wide_retrieve(legal_query, concept_tag)。
                       为 None 时，INSUFFICIENT_EVIDENCE 结果跳过本地兜底重检索，
                       直接进入 LLM 复核（wide_retrieval_articles 传空列表）。
            web_search: 联网搜索函数，签名与 search_legal_web 一致。为 None 时
                        不进行联网兜底。
            max_workers: 并发线程数
        """
        self.llm_call = llm_call
        self.retriever = retriever
        self.web_search = web_search
        self.max_workers = max_workers

    @staticmethod
    def needs_review(risk_result: dict) -> bool:
        """只有类推/原则结论和证据不足结论需要进入 Reviewer。"""
        return (
            risk_result.get("status") == "INSUFFICIENT_EVIDENCE"
            or risk_result.get("reasoning_basis") in {"ANALOGY", "PRINCIPLE"}
        )

    def review_one(self, risk_result: dict) -> Optional[ReviewResult]:
        """复核单条 RiskResult（dict 形式，已 model_dump）"""
        status = risk_result.get("status", "")

        wide_articles: list[dict] = []
        if status == "INSUFFICIENT_EVIDENCE" and self.retriever is not None:
            try:
                wide_articles = self.retriever.wide_retrieve(
                    legal_query=risk_result.get("legal_query", ""),
                    concept_tag=risk_result.get("concept_tag", ""),
                )
            except Exception as e:
                logger.warning(
                    "wide_retrieve 失败 [%s]: %s，兜底重检索跳过",
                    risk_result.get("concept_tag", ""), e,
                )

        result = self._call_reviewer(risk_result, wide_articles, [])
        if result is None:
            return self._fallback_result(risk_result, bool(wide_articles))

        # 本地宽检索仍无法消除证据不足时，才执行联网法律检索。搜索词只用
        # legal_query/concept_tag，不包含合同条款原文。
        if (
            status == "INSUFFICIENT_EVIDENCE"
            and result.final_status == "INSUFFICIENT_EVIDENCE"
            and self.web_search is not None
        ):
            external_results: list[dict] = []
            try:
                query = build_legal_search_query(
                    risk_result.get("legal_query", ""),
                    risk_result.get("concept_tag", ""),
                )
                external_results = self.web_search(
                    query,
                    max_results=5,
                    search_depth="advanced",
                )
                logger.info(
                    "联网法律检索 [%s]: %d 条",
                    risk_result.get("concept_tag", ""),
                    len(external_results),
                )
            except Exception as e:
                logger.warning(
                    "联网法律检索失败 [%s]: %s",
                    risk_result.get("concept_tag", ""), e,
                )

            if external_results:
                external_review = self._call_reviewer(
                    risk_result,
                    wide_articles,
                    external_results,
                )
                if external_review is not None:
                    data = external_review.model_dump()
                    data["external_search_attempted"] = True
                    data["external_search_sources"] = list(dict.fromkeys(
                        item.get("url", "")
                        for item in external_results
                        if item.get("url")
                    ))
                    if data.get("final_status") == "INSUFFICIENT_EVIDENCE":
                        data["requires_external_search"] = True
                    else:
                        data["verdict"] = "RESOLVED_BY_EXTERNAL_SEARCH"
                        data["requires_external_search"] = False
                    result = ReviewResult(**data)
            else:
                data = result.model_dump()
                data["external_search_attempted"] = True
                data["requires_external_search"] = True
                result = ReviewResult(**data)

        return self._normalize_transition(risk_result, result)

    def _call_reviewer(
        self,
        risk_result: dict,
        wide_articles: list[dict],
        external_results: list[dict],
    ) -> Optional[ReviewResult]:
        """调用一次 Reviewer LLM 并补齐不可由模型可靠生成的标识字段。"""
        user_prompt = build_reviewer_user_prompt(
            risk_result,
            wide_articles,
            external_results,
        )
        raw = ""
        try:
            raw = self.llm_call(REVIEWER_SYSTEM, user_prompt)
            data = self._parse_response(raw)

            data["clause_id"] = data.get("clause_id") or risk_result.get("clause_id", "")
            data["concept_tag"] = data.get("concept_tag") or risk_result.get("concept_tag", "")
            data["legal_query"] = data.get("legal_query") or risk_result.get("legal_query", "")
            data["original_status"] = (
                data.get("original_status") or risk_result.get("status", "")
            )

            return ReviewResult(**data)
        except Exception as e:
            logger.error(
                "ReviewerAgent 复核失败 [%s]: %s | raw前200字: %r",
                risk_result.get("concept_tag", ""), e, raw[:200],
            )
            return None

    @staticmethod
    def _fallback_result(
        risk_result: dict,
        fallback_attempted: bool,
    ) -> ReviewResult:
        """复核调用失败时保留 RiskAgent 原结论，不静默改变状态。"""
        return ReviewResult(
            clause_id=risk_result.get("clause_id", ""),
            concept_tag=risk_result.get("concept_tag", ""),
            legal_query=risk_result.get("legal_query", ""),
            original_status=risk_result.get("status", ""),
            verdict="AFFIRMED",
            review_notes="复核调用失败，保留 RiskAgent 原结论并建议人工复核。",
            fallback_attempted=fallback_attempted,
            requires_external_search=(
                risk_result.get("status") == "INSUFFICIENT_EVIDENCE"
            ),
            final_status=risk_result.get("status", ""),
            final_risk=risk_result.get("risk"),
        )

    @staticmethod
    def _normalize_transition(
        risk_result: dict,
        review: ReviewResult,
    ) -> ReviewResult:
        """
        对类推复核施加确定性状态约束。

        只有明确 INVALID 才能把已有 RISK_FOUND/NO_RISK 改为证据不足；
        UNCERTAIN 代表需要标注，而不是默认推翻。
        """
        basis = risk_result.get("reasoning_basis")
        if basis not in {"ANALOGY", "PRINCIPLE"}:
            return review

        original_status = risk_result.get("status", "")
        validity = (review.analogy_validity or "UNCERTAIN").upper()
        data = review.model_dump()
        data["analogy_validity"] = validity

        if validity == "INVALID":
            data["verdict"] = "REJECTED"
            data["final_status"] = "INSUFFICIENT_EVIDENCE"
            data["final_risk"] = None
            return ReviewResult(**data)

        # VALID/UNCERTAIN 都不得改变原结论方向。
        data["final_status"] = original_status
        if original_status == "RISK_FOUND":
            risk = data.get("final_risk") or risk_result.get("risk")
            if validity == "UNCERTAIN" and risk and risk.get("level") == "HIGH":
                risk = {**risk, "level": "MEDIUM"}
            data["final_risk"] = risk
            data["verdict"] = (
                "DOWNGRADED" if validity == "UNCERTAIN" else
                ("DOWNGRADED" if review.verdict == "DOWNGRADED" else "AFFIRMED")
            )
        else:
            data["final_risk"] = None
            data["verdict"] = "AFFIRMED"
        return ReviewResult(**data)

    def review_all(self, risk_results: list) -> list[ReviewResult]:
        """
        并行复核。

        Args:
            risk_results: RiskResult 列表（对象或 dict 均可）
        """
        if not risk_results:
            return []

        dicts = [
            r.model_dump() if hasattr(r, "model_dump") else r
            for r in risk_results
        ]

        candidates = [item for item in dicts if self.needs_review(item)]
        skipped = len(dicts) - len(candidates)
        logger.info(
            "ReviewerAgent: %d 条待复核，%d 条 DIRECT 结论直接沿用",
            len(candidates), skipped,
        )
        if not candidates:
            return []

        results: list[Optional[ReviewResult]] = [None] * len(candidates)

        def _task(idx: int, rr: dict) -> Optional[ReviewResult]:
            return self.review_one(rr)

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(_task, i, rr): i
                for i, rr in enumerate(candidates)
            }
            for future in as_completed(futures):
                i = futures[future]
                try:
                    results[i] = future.result()
                except Exception as e:
                    logger.error("ReviewerAgent[%d] 异常: %s", i, e)

        valid = [r for r in results if r is not None]
        stats = {
            "AFFIRMED": sum(1 for r in valid if r.verdict == "AFFIRMED"),
            "REJECTED": sum(1 for r in valid if r.verdict == "REJECTED"),
            "DOWNGRADED": sum(1 for r in valid if r.verdict == "DOWNGRADED"),
            "RESOLVED_BY_FALLBACK": sum(1 for r in valid if r.verdict == "RESOLVED_BY_FALLBACK"),
            "RESOLVED_BY_EXTERNAL_SEARCH": sum(
                1 for r in valid
                if r.verdict == "RESOLVED_BY_EXTERNAL_SEARCH"
            ),
        }
        needs_external = sum(1 for r in valid if r.requires_external_search)
        logger.info(
            "ReviewerAgent 完成: %d 条, AFFIRMED=%d REJECTED=%d DOWNGRADED=%d "
            "RESOLVED_BY_FALLBACK=%d RESOLVED_BY_EXTERNAL_SEARCH=%d, "
            "仍需外部/人工检索=%d",
            len(valid), stats["AFFIRMED"], stats["REJECTED"], stats["DOWNGRADED"],
            stats["RESOLVED_BY_FALLBACK"],
            stats["RESOLVED_BY_EXTERNAL_SEARCH"], needs_external,
        )
        return valid

    @staticmethod
    def _parse_response(raw: str) -> dict:
        text = raw.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:]) if len(lines) > 1 else text
            if text.endswith("```"):
                text = text[:-3]
        return json.loads(text)


def create_reviewer_agent(
    retriever=None,
    enable_web_search: bool = True,
    api_key: str = "",
    base_url: str = "",
    model: str = "deepseek-v4-pro",
    max_tokens: int = 8192,
    temperature: float = 0.1,
    max_workers: int = 6,
) -> ReviewerAgent:
    """基于 DeepSeek 创建 reviewer_agent 的便捷工厂（深度思考版本）"""
    try:
        from ..config.settings import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL
    except ImportError:
        from config.settings import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL
    from openai import OpenAI

    _api_key = api_key or DEEPSEEK_API_KEY
    _base_url = base_url or DEEPSEEK_BASE_URL

    if not _api_key:
        raise ValueError("未配置 DEEPSEEK_API_KEY")

    client = OpenAI(api_key=_api_key, base_url=_base_url)

    def _call(sys_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=messages,
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "enabled"}},
        )
        content = response.choices[0].message.content or ""
        if content.strip():
            return content

        # 同 risk_agent：深度思考模式未正确输出结束标记时 content 留空，
        # 关闭思考重试一次。
        logger.warning("深度思考模式返回空 content，关闭思考重试一次")
        retry_response = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=messages,
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "disabled"}},
        )
        return retry_response.choices[0].message.content or ""

    web_search = None
    if enable_web_search:
        try:
            from .web_search import search_legal_web
            from ..config.settings import TAVILY_API_KEY
        except ImportError:
            try:
                from agents.web_search import search_legal_web
                from config.settings import TAVILY_API_KEY
            except ImportError as exc:
                logger.warning("联网法律检索不可用: %s", exc)
                search_legal_web = None
                TAVILY_API_KEY = ""
        if TAVILY_API_KEY and search_legal_web:
            web_search = search_legal_web
        else:
            logger.warning(
                "未配置 TAVILY_API_KEY，Reviewer 将只使用本地宽检索"
            )

    return ReviewerAgent(
        llm_call=_call,
        retriever=retriever,
        web_search=web_search,
        max_workers=max_workers,
    )
