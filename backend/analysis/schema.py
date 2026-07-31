"""风险分析输出结构"""

from pydantic import BaseModel, Field


class RiskDetail(BaseModel):
    """风险结论"""
    level: str = Field(description="风险等级: HIGH | MEDIUM | LOW")
    category: str = Field(description="风险类别，如 '违约金过高' '违法免责'")
    summary: str = Field(description="一句话风险总结")


class Analysis(BaseModel):
    """法律分析过程"""
    facts: list[str] = Field(description="从合同提取的关键事实，不含法律评价")
    reasoning: list[str] = Field(description="基于法条的推理过程，每步对应 evidence")


class Evidence(BaseModel):
    """单条法律依据"""
    article: str = Field(description="法条编号，如 '第五百八十五条'")
    relevance: str = Field(description="相关程度: HIGH | MEDIUM | LOW")
    reason: str = Field(description="引用该法条的理由")


class Suggestion(BaseModel):
    """修改建议"""
    action: str = Field(description="KEEP | MODIFY | DELETE | MANUAL_REVIEW")
    content: str = Field(description="面向用户的修改建议")


class UnusedArticle(BaseModel):
    """检索到但未采用的法条"""
    article: str = Field(description="法条编号")
    reason: str = Field(description="未采用原因")


class ReviewResult(BaseModel):
    """单条 RiskResult 的复核结果（reviewer_agent 输出）"""

    clause_id: str = Field(description="合同条款唯一标识，对应 RiskResult.clause_id")
    concept_tag: str = Field(description="法律概念标签，对应 RiskResult.concept_tag")
    legal_query: str = Field(default="", description="对应 RiskResult.legal_query")

    original_status: str = Field(description="被复核的 RiskAgent 结论: RISK_FOUND | NO_RISK | INSUFFICIENT_EVIDENCE")

    verdict: str = Field(
        description="复核结论: AFFIRMED（结论成立）| REJECTED（结论不成立，需重新判断）| "
                     "DOWNGRADED（结论方向对但强度/等级需调低）| "
                     "RESOLVED_BY_FALLBACK（本地兜底后已给出结论）| "
                     "RESOLVED_BY_EXTERNAL_SEARCH（联网检索后已给出结论）",
    )

    review_notes: str = Field(default="", description="复核依据，说明为什么认可/推翻/降级原结论")

    # ── ANALOGY/PRINCIPLE 复核专用字段（RiskResult.reasoning_basis 非 DIRECT 时填写）──
    analogy_validity: str | None = Field(
        default=None,
        description="类推/原则依据是否成立: VALID | INVALID | UNCERTAIN。仅当被复核结论的 reasoning_basis 为 ANALOGY 或 PRINCIPLE 时填写",
    )

    # ── 兜底重检索专用字段（original_status == INSUFFICIENT_EVIDENCE 时填写）──
    fallback_attempted: bool = Field(default=False, description="是否执行了兜底重检索")
    fallback_new_articles: list[str] = Field(
        default_factory=list,
        description="兜底重检索找到但原 risk_agent 未见过的法条编号",
    )
    requires_external_search: bool = Field(
        default=False,
        description="现有证据仍不足，需要进一步联网搜索或人工检索",
    )
    external_search_attempted: bool = Field(
        default=False,
        description="是否已经执行联网法律检索",
    )
    external_search_sources: list[str] = Field(
        default_factory=list,
        description="联网检索实际用于复核的来源 URL",
    )

    final_status: str = Field(description="复核后的最终结论状态: RISK_FOUND | NO_RISK | INSUFFICIENT_EVIDENCE")
    final_risk: RiskDetail | None = Field(default=None, description="复核后的最终风险结论，final_status=RISK_FOUND 时填写")


class RiskResult(BaseModel):
    """单条合同条款的风险审查结果"""

    clause_id: str = Field(description="合同条款唯一标识")
    concept_tag: str = Field(description="法律概念标签")
    legal_query: str = Field(default="", description="本次审查的具体法律问题")
    status: str = Field(description="RISK_FOUND | NO_RISK | INSUFFICIENT_EVIDENCE")
    reason: str | None = Field(default=None, description="INSUFFICIENT_EVIDENCE 时说明原因（一句话）")
    reasoning_basis: str | None = Field(
        default=None,
        description="结论依据类型: DIRECT（法条直接对应）| ANALOGY（类推适用相邻制度）| PRINCIPLE（依据诚实信用/公平等一般原则）。仅 RISK_FOUND/NO_RISK 时填写，供 reviewer 重点复核 ANALOGY/PRINCIPLE 结论",
    )

    risk: RiskDetail | None = Field(default=None, description="风险结论（status=RISK_FOUND 时必填）")

    analysis: Analysis | None = Field(default=None, description="法律分析过程")

    evidence: list[Evidence] = Field(default_factory=list, description="实际采用的法律依据")

    suggestion: Suggestion | None = Field(default=None, description="修改建议")

    evidence_strength: str = Field(description="法律证据支撑强度: HIGH | MEDIUM | LOW")

    # ── 供 reviewer_agent 使用 ──
    used_articles: list[str] = Field(
        default_factory=list,
        description="实际参与推理的法条编号列表",
    )
    unused_articles: list[UnusedArticle] = Field(
        default_factory=list,
        description="检索到但未采用的法条及原因",
    )
