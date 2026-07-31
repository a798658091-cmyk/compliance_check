"""
风险审查 Agent：合同条款 + 检索法条 → LLM → RiskResult。

管道位置:
  retriever_agent (RetrievalResult[])
       │
       ▼
  risk_agent (条款 + 法条 → 法律风险判断)
       │
       ▼
  reviewer_agent (复核)
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, List, Optional

try:
    from .prompts import RISK_AGENT_SYSTEM, build_risk_user_prompt
    from ..analysis.schema import RiskResult
except ImportError:
    from agents.prompts import RISK_AGENT_SYSTEM, build_risk_user_prompt
    from analysis.schema import RiskResult

logger = logging.getLogger(__name__)


class RiskAgent:
    """
    风险审查 Agent。

    用法:
        agent = RiskAgent(llm_call=my_llm)
        results = agent.analyze_all(retrieval_results, clause_map)
    """

    def __init__(
        self,
        llm_call: Callable,
        max_workers: int = 6,
    ):
        self.llm_call = llm_call
        self.max_workers = max_workers

    def analyze_one(
        self,
        clause_text: str,
        concept_tag: str,
        legal_query: str,
        retrieved_articles: list[dict],
    ) -> Optional[RiskResult]:
        """分析单条条款"""
        if not retrieved_articles:
            return RiskResult(
                clause_id="",
                concept_tag=concept_tag,
                legal_query=legal_query,
                status="INSUFFICIENT_EVIDENCE",
                evidence_strength="LOW",
                reason="检索未返回任何法条，无法进行分析。",
            )

        user_prompt = build_risk_user_prompt(
            clause_text, concept_tag, legal_query, retrieved_articles,
        )

        raw = ""
        try:
            raw = self.llm_call(RISK_AGENT_SYSTEM, user_prompt)
            data = self._parse_response(raw)

            # LLM 不会输出 clause_id，在这里补上；用 or 而非 dict.get 默认值，
            # 防御 LLM 显式输出 "clause_id": null 导致默认值被绕过
            data["clause_id"] = data.get("clause_id") or ""
            data["concept_tag"] = data.get("concept_tag") or concept_tag

            # 防御：LLM 可能把 facts/reasoning 输出为字符串
            for field in ("facts", "reasoning"):
                if "analysis" in data and isinstance(data["analysis"].get(field), str):
                    data["analysis"][field] = [data["analysis"][field]]

            return RiskResult(**data)
        except Exception as e:
            logger.error(
                "RiskAgent 分析失败 [%s]: %s | raw前200字: %r",
                concept_tag, e, raw[:200],
            )
            # 降级为 INSUFFICIENT_EVIDENCE，而不是静默丢弃该审查点，
            # 确保 reviewer 阶段能看到"这里需要人工核查"而不是数据消失
            return RiskResult(
                clause_id="",
                concept_tag=concept_tag,
                legal_query=legal_query,
                status="INSUFFICIENT_EVIDENCE",
                evidence_strength="LOW",
                reason=f"模型输出解析失败（{type(e).__name__}），需人工复核。",
            )

    def analyze_all(
        self,
        retrieval_results: list,
        clause_map: dict[str, str],
    ) -> list[RiskResult]:
        """
        并行分析。

        Args:
            retrieval_results: RetrievalResult 列表
            clause_map:        {clause_id: raw_content}
        """
        if not retrieval_results:
            return []

        logger.info("RiskAgent: %d 条待分析", len(retrieval_results))

        results: list[Optional[RiskResult]] = [None] * len(retrieval_results)

        def _task(idx: int, rr) -> Optional[RiskResult]:
            clause_text = clause_map.get(rr.source_clause_id, "")
            result = self.analyze_one(
                clause_text=clause_text,
                concept_tag=rr.concept_tag,
                legal_query=rr.legal_query,
                retrieved_articles=rr.hits,
            )
            if result:
                result.clause_id = rr.source_clause_id
            return result

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(_task, i, rr): i
                for i, rr in enumerate(retrieval_results)
            }
            for future in as_completed(futures):
                i = futures[future]
                try:
                    results[i] = future.result()
                except Exception as e:
                    logger.error("RiskAgent[%d] 异常: %s", i, e)

        valid = [r for r in results if r is not None]
        stats = {
            "RISK_FOUND": sum(1 for r in valid if r.status == "RISK_FOUND"),
            "NO_RISK": sum(1 for r in valid if r.status == "NO_RISK"),
            "INSUFFICIENT_EVIDENCE": sum(
                1 for r in valid if r.status == "INSUFFICIENT_EVIDENCE"
            ),
        }
        logger.info(
            "RiskAgent 完成: %d 条, RISK=%d NO=%d INSUFF=%d",
            len(valid),
            stats["RISK_FOUND"],
            stats["NO_RISK"],
            stats["INSUFFICIENT_EVIDENCE"],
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


def create_risk_agent(
    api_key: str = "",
    base_url: str = "",
    model: str = "deepseek-v4-pro",
    max_tokens: int = 16384,
    temperature: float = 0.1,
    max_workers: int = 6,
) -> RiskAgent:
    """基于 DeepSeek 创建 risk_agent 的便捷工厂（深度思考版本）"""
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

        # 深度思考模式已知问题：模型未正确输出 </think> 结束标记时，
        # 全部内容会被路由进 reasoning_content，content 留空。
        # 见 https://api-docs.deepseek.com/guides/json_mode
        # 兜底：关闭深度思考重试一次，保证不丢这条审查点。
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

    return RiskAgent(llm_call=_call, max_workers=max_workers)
