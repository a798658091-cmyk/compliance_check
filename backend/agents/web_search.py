"""Reviewer 使用的 Tavily 联网法律检索工具。"""

from __future__ import annotations

from typing import Any

try:
    from ..config.settings import (
        TAVILY_API_KEY,
        TAVILY_MAX_RESULTS,
        TAVILY_SEARCH_DEPTH,
    )
except ImportError:
    from config.settings import (
        TAVILY_API_KEY,
        TAVILY_MAX_RESULTS,
        TAVILY_SEARCH_DEPTH,
    )


# 优先检索国家机关和权威法律站点，降低把普通文章当成法律依据的风险。
LEGAL_SOURCE_DOMAINS = [
    "flk.npc.gov.cn",
    "gov.cn",
    "court.gov.cn",
    "moj.gov.cn",
]


def build_legal_search_query(legal_query: str, concept_tag: str = "") -> str:
    """
    构造不包含合同原文的法律检索词。

    只使用 Decomposer 已经抽象出的法律问题和概念标签，避免把合同条款、
    当事人名称、账号等原始内容发送给第三方服务。
    """
    query = " ".join((concept_tag.strip(), legal_query.strip())).strip()
    return f"中华人民共和国 {query[:180]} 法律规定 司法解释 裁判规则"


def search_legal_web(
    query: str,
    max_results: int = TAVILY_MAX_RESULTS,
    search_depth: str = TAVILY_SEARCH_DEPTH,
) -> list[dict[str, str]]:
    """
    执行 Tavily 法律检索。

    返回字段：title、url、content。调用方必须把这些内容视为待核验材料，
    不能仅凭搜索摘要直接认定法律结论。
    """
    try:
        from tavily import TavilyClient
    except ImportError as exc:
        raise ImportError(
            "tavily-python 未安装，请执行: pip install tavily-python"
        ) from exc

    if not TAVILY_API_KEY:
        raise ValueError("未配置 TAVILY_API_KEY")

    client = TavilyClient(api_key=TAVILY_API_KEY)
    response: dict[str, Any] = client.search(
        query=query,
        max_results=max(1, min(max_results, TAVILY_MAX_RESULTS)),
        search_depth=search_depth or TAVILY_SEARCH_DEPTH,
        include_answer=False,
        include_raw_content=False,
        include_domains=LEGAL_SOURCE_DOMAINS,
        timeout=30,
    )

    results: list[dict[str, str]] = []
    for item in response.get("results", []):
        url = str(item.get("url", "")).strip()
        content = str(item.get("content", "")).strip()
        if not url or not content:
            continue
        results.append(
            {
                "title": str(item.get("title", "")).strip(),
                "url": url,
                "content": content[:1200],
            }
        )
    return results
