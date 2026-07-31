"""
合同条款分派器：基于 MinerU 结构化区域拆分条款

核心思路（不用正则匹配文本，而是利用 MinerU 的区域结构属性）:

  1. 条款层级识别
     - 「条」级标题: MinerU 标注为 heading 类型 + 字体大于正文 + 加粗
     - 「款」级编号: MinerU 标注为 list_item 类型，或短行 + 缩进变化
     - 正文段落: paragraph 类型，字体与正文一致

  2. 区域分组
     - 扫描 region 列表，检测 "条级标题" → 开启一个新的 article 分组
     - 条标题之后的所有 region 属于该条，直到遇到下一条标题
     - 同一 article 组内，按 list_item / paragraph 类型区分 "款" 与 "正文"

  3. 层级路径拼接（与 law_chunker 对称）
     - 法律侧:  法律名 | 编 | 章 | 第X条 | 正文
     - 合同侧:  合同名 | 第X条 标题 | 第N款 | 正文

与纯正则方案的区别:
  - 边界检测依赖 MinerU 的 type/bbox/font_size，而非在原始文本中搜索"第X条"
  - 即使合同编号格式异常（如 "Article 3"），只要 MinerU 将其识别为 heading，
    dispatcher 仍能正确划分
  - 正文中出现 "第X条" 引用不会误触发拆分

用法:
    from ingestion.doc_parser import DocParser
    from agents.dispatcher import ContractDispatcher

    parser = DocParser()
    dispatcher = ContractDispatcher()

    regions = parser.parse("contract.pdf")
    clauses = dispatcher.dispatch(regions, doc_name="房屋租赁合同")
"""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

try:
    from ..ingestion.doc_parser import ContentRegion
except ImportError:
    from ingestion.doc_parser import ContentRegion  # 直接运行时使用绝对导入

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# 数据结构
# ══════════════════════════════════════════════════════════

@dataclass
class ClauseItem:
    """
    合同条款项 —— dispatcher 的最小输出单元。

    每条 ClauseItem 对应合同中独立的"一款"，
    可单独送入 retriever_agent 做法律检索和 risk_agent 做风险判断。

    Attributes:
        clause_id:      全局唯一编号 "clause_001"
        text:           带层级路径的完整文本（直接用于向量检索 / LLM 输入）
                        格式: "合同名 | 第X条 标题 | 第N款 | 正文"
        article_no:     所属条号，如 "第三条"
        article_title:  条标题，如 "租金计算及支付方式"
        clause_no:      款号，如 "第1款"（无编号时为 "正文"）
        raw_content:    纯正文（不含层级前缀）
        metadata:       结构化元数据（可用于过滤、溯源、前端高亮定位）
    """
    clause_id: str
    text: str
    article_no: str = ""
    article_title: str = ""
    clause_no: str = ""
    raw_content: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "clause_id": self.clause_id,
            "text": self.text,
            "article_no": self.article_no,
            "article_title": self.article_title,
            "clause_no": self.clause_no,
            "raw_content": self.raw_content,
            "metadata": self.metadata,
        }


@dataclass
class _ArticleGroup:
    """内部结构: 一条（第X条）下的所有区域"""
    article_no: str
    article_title: str
    heading_region: ContentRegion
    body_regions: List[ContentRegion] = field(default_factory=list)


# ══════════════════════════════════════════════════════════
# ContractDispatcher
# ══════════════════════════════════════════════════════════

class ContractDispatcher:
    """
    合同条款分派器。

    将 MinerU 解析出的 ContentRegion 列表重组为 ClauseItem 列表。
    每个 ClauseItem 代表合同中可独立审查的最小语义单元（款级）。
    """

    # ─── 结构阈值（可通过构造函数覆盖）─────────────────

    # 标题判定阈值
    HEADING_FONT_RATIO = 1.15       # 字体 > 正文字体 × 此值 → 可能是标题
    HEADING_MAX_LINE_LEN = 80       # 标题通常不超过 80 字符
    BODY_FONT_SIZE_FALLBACK = 10.0  # 无法推断正文大小时的回退值

    def __init__(
        self,
        heading_font_ratio: float = 1.15,
        heading_max_line_len: int = 80,
    ):
        """
        Args:
            heading_font_ratio:  标题字体需大于正文字体的倍数
            heading_max_line_len: 标题文本最大长度（超过则视为正文）
        """
        self.heading_font_ratio = heading_font_ratio
        self.heading_max_line_len = heading_max_line_len

    # ─── 主入口 ──────────────────────────────────────────

    def dispatch(
        self, regions: List[ContentRegion], doc_name: str = ""
    ) -> List[ClauseItem]:
        """
        将结构化区域列表拆分为条款列表。

        Args:
            regions:   MinerU 解析出的 ContentRegion 列表（按阅读顺序）
            doc_name:  文档名称（合同文件名），用于拼接 chunk text

        Returns:
            ClauseItem 列表，按原文档条款顺序排列
        """
        if not regions:
            logger.warning("区域列表为空")
            return []

        # 1. 推断正文基础字体大小（用于标题判定）
        body_font_size = self._infer_body_font_size(regions)
        logger.debug("推断正文字体: %.1fpt", body_font_size)

        # 2. 标记每个区域的层级角色
        self._classify_regions(regions, body_font_size)

        # 部分政府/行业模板不用“第X条”，而用“一、二、三……”作为
        # 一级章节。只有在整份文档完全没有条级标题时才启用该兜底，
        # 避免把常规合同条款内部的中文编号误升为新章节。
        if not any(region.level == 1 for region in regions):
            for region in regions:
                if self._is_chinese_section_heading(region.text):
                    region.type = "heading"
                    region.level = 1

        # 3. 按"条"分组
        article_groups = self._group_by_article(regions)

        # 4. 每组内拆"款"
        clauses: List[ClauseItem] = []
        for group in article_groups:
            clauses.extend(self._split_article_into_clauses(group, doc_name))

        # 5. 处理文档前导（第一条标题之前的内容，如有实质条款）
        preamble = self._extract_preamble(regions, article_groups, doc_name)
        if preamble:
            clauses = [preamble] + clauses

        # 6. 生成全局连续编号
        for i, clause in enumerate(clauses):
            clause.clause_id = f"clause_{i + 1:04d}"
            clause.metadata["clause_index"] = i

        logger.info(
            "分派完成: %d 条 → %d 款 (文档: %s)",
            len(article_groups), len(clauses), doc_name or "(未命名)",
        )
        return clauses

    # ─── 字体推断 ───────────────────────────────────────

    def _infer_body_font_size(self, regions: List[ContentRegion]) -> float:
        """
        推断正文基础字体大小。

        策略: 取所有 paragraph 类型区域字体大小的中位数。
        中位数比均值更鲁棒，不受孤立的大标题/小脚注影响。
        """
        para_sizes = [
            r.font_size for r in regions
            if r.type == "paragraph" and r.font_size is not None and r.font_size > 0
        ]
        if not para_sizes:
            return self.BODY_FONT_SIZE_FALLBACK

        para_sizes.sort()
        n = len(para_sizes)
        if n % 2 == 1:
            return para_sizes[n // 2]
        return (para_sizes[n // 2 - 1] + para_sizes[n // 2]) / 2

    # ─── 区域分类（核心: 用结构属性而非正则）────────────

    def _classify_regions(
        self, regions: List[ContentRegion], body_font_size: float
    ) -> None:
        """
        原地修改每个 region，在 MinerU 的 type 基础上进一步细化:
          - level=1: 条级标题
          - level=2: 款级编号行
          - level=0: 正文

        判定依据（不使用正则搜索文本内容）:
          1. MinerU 原始 type 标注 (heading / list_item / paragraph)
          2. 字体大小是否显著大于正文
          3. 是否加粗
          4. 文本长度（标题通常较短）
          5. 是否列表项
        """
        for r in regions:
            font_size = r.font_size or body_font_size

            # ── 条级标题 ──
            # MinerU 标记为 heading + 字体大于正文 + (加粗 或 短行)
            is_heading_type = r.type in ("heading",)
            is_larger_font = font_size >= body_font_size * self.heading_font_ratio
            is_short_line = len(r.text) <= self.heading_max_line_len

            if is_heading_type and is_larger_font:
                r.level = 1
            elif is_heading_type and is_short_line and r.is_bold:
                r.level = 1
            elif r.type == "heading" and is_short_line:
                # 弱信号: MinerU 说是 heading 且较短 → 倾向认为是标题
                r.level = 1
            # ── 款级 ──
            # MinerU 标记为 list_item，或 段落较短 + 字体略大于正文
            elif r.type == "list_item":
                r.level = 2
            elif is_larger_font and r.font_size and r.font_size <= body_font_size * 1.3:
                # 字体微大于正文但没达到标题程度 → 可能是款编号
                r.level = 2
            else:
                r.level = 0  # 正文

    # ─── 按条分组 ───────────────────────────────────────

    @staticmethod
    def _is_chinese_section_heading(text: str) -> bool:
        """识别“一、标题”“十一、标题”式的短章节标题。"""
        stripped = text.strip()
        separator_index = stripped.find("、")
        if separator_index <= 0 or separator_index > 3 or len(stripped) > 40:
            return False
        chinese_numbers = set("一二三四五六七八九十百")
        return all(
            char in chinese_numbers
            for char in stripped[:separator_index]
        )

    def _group_by_article(
        self, regions: List[ContentRegion]
    ) -> List[_ArticleGroup]:
        """
        扫描 region 列表，每当遇到 level=1 的标题区域就开启新分组。
        标题后的所有区域归属当前组，直到下一个标题。
        """
        groups: List[_ArticleGroup] = []
        current: Optional[_ArticleGroup] = None

        for r in regions:
            if r.level == 1:
                # 遇到新条标题 → 收束上一组，开启新组
                title_info = self._parse_article_heading(r.text)
                current = _ArticleGroup(
                    article_no=title_info[0],
                    article_title=title_info[1],
                    heading_region=r,
                )
                groups.append(current)
            elif current is not None:
                # 正文区域，归属当前条
                current.body_regions.append(r)
            # else: 第一条标题之前的区域（前导文字），由 _extract_preamble 处理

        return groups

    @staticmethod
    def _parse_article_heading(text: str) -> Tuple[str, str]:
        """
        从条标题文本中提取条号和标题。

        输入: "第三条 租金计算及支付方式"
        输出: ("第三条", "租金计算及支付方式")

        这是从标题区域中提取结构化信息（提取而非边界检测），
        用简单的字符串切分而非正则扫描全文。
        """
        text = text.strip()
        # 找到第一个空格/tab之后的内容作为标题
        for sep in (" ", "\t", "　", "、", "—", "——"):
            if sep in text:
                parts = text.split(sep, 1)
                no = parts[0].strip()
                title = parts[1].strip() if len(parts) > 1 else ""
                # 确认前半部分看起来像条号
                if no.startswith("第") or (len(no) < 15 and ("条" in no or any(
                    c in no for c in "一二三四五六七八九十百千"
                ))):
                    return (no, title)

        # 没有分隔符 → 整个文本当条号/标题
        return (text, "")

    # ─── 款级拆分 ───────────────────────────────────────

    def _split_article_into_clauses(
        self, group: _ArticleGroup, doc_name: str
    ) -> List[ClauseItem]:
        """
        在一条（article）内部拆分为款（clause）。

        拆分策略（顺序尝试）:
          1. 如果 body_regions 中有 level=2 的 region（MinerU 识别为 list_item），
             每个 level=2 region 作为一款，其后的 paragraph 合并入该款
          2. 如果没有 level=2 region，按 region 逐个拆——每个 paragraph 独立为一款
          3. 合并过短的内容到相邻款中
        """
        has_list_items = any(r.level == 2 for r in group.body_regions)

        if has_list_items:
            clauses = self._split_by_list_items(group, doc_name)
        else:
            clauses = self._split_by_paragraphs(group, doc_name)

        # 合并过短条款（如 "甲方：" 这种单行）
        clauses = self._merge_short_clauses(clauses)

        return clauses

    def _split_by_list_items(
        self, group: _ArticleGroup, doc_name: str
    ) -> List[ClauseItem]:
        """按 MinerU 标注的 list_item 拆分"""
        clauses: List[ClauseItem] = []
        clause_no_counter = 0
        pending_content: List[str] = []
        pending_source_region: ContentRegion | None = None

        for r in group.body_regions:
            if r.level == 2:
                # 遇到新的款级 → 收束上一款
                if pending_content and pending_source_region is not None:
                    clause_no_counter += 1
                    clauses.append(self._build_clause_item(
                        doc_name=doc_name,
                        article_no=group.article_no,
                        article_title=group.article_title,
                        clause_no=f"第{clause_no_counter}款",
                        raw_content="\n".join(pending_content),
                        source_region=pending_source_region,
                    ))
                pending_content = [r.text]
                pending_source_region = r
            else:
                pending_content.append(r.text)
                if pending_source_region is None:
                    pending_source_region = r

        # 收束最后一款
        if pending_content and pending_source_region is not None:
            clause_no_counter += 1
            clauses.append(self._build_clause_item(
                doc_name=doc_name,
                article_no=group.article_no,
                article_title=group.article_title,
                clause_no=f"第{clause_no_counter}款",
                raw_content="\n".join(pending_content),
                source_region=pending_source_region,
            ))

        return clauses

    def _split_by_paragraphs(
        self, group: _ArticleGroup, doc_name: str
    ) -> List[ClauseItem]:
        """无 list_item 时，每个 paragraph 独立为一款"""
        clauses: List[ClauseItem] = []
        clause_no_counter = 0

        for r in group.body_regions:
            if r.type in ("image", "table"):
                continue  # 跳过图表（后续可单独处理）
            clause_no_counter += 1
            clauses.append(self._build_clause_item(
                doc_name=doc_name,
                article_no=group.article_no,
                article_title=group.article_title,
                clause_no=f"第{clause_no_counter}款",
                raw_content=r.text,
                source_region=r,
            ))

        # 如果一条内只有一个段落，就不编号为"第1款"
        if len(clauses) == 1:
            clauses[0].clause_no = ""

        return clauses

    def _merge_short_clauses(
        self, clauses: List[ClauseItem], min_len: int = 15
    ) -> List[ClauseItem]:
        """将过短的内容合并到相邻条款中"""
        if len(clauses) <= 1:
            return clauses

        merged: List[ClauseItem] = []
        for c in clauses:
            if merged and len(c.raw_content) < min_len:
                # 合并到前一条
                prev = merged[-1]
                prev.raw_content += "\n" + c.raw_content
                prev.text = self._build_clause_text(
                    prev.metadata.get("doc_name", ""),
                    prev.article_no,
                    prev.article_title,
                    prev.clause_no,
                    prev.raw_content,
                )
            else:
                merged.append(c)
        return merged

    # ─── 前导文字 ───────────────────────────────────────

    def _extract_preamble(
        self,
        regions: List[ContentRegion],
        article_groups: List[_ArticleGroup],
        doc_name: str,
    ) -> Optional[ClauseItem]:
        """
        提取第一条标题之前的文本作为"前导条款"。

        合同的前导（双方信息、法律依据等）也可能包含需要审查的内容，
        如 "根据《中华人民共和国民法典》..." 本身就隐含法律适用声明。
        """
        if not article_groups:
            return None

        first_heading = article_groups[0].heading_region
        preamble_regions = []
        for r in regions:
            if r.region_id >= first_heading.region_id:
                break
            if r.type not in ("image", "header", "footer"):
                preamble_regions.append(r)

        if not preamble_regions:
            return None

        raw = "\n".join(r.text for r in preamble_regions).strip()
        if not raw:
            return None

        return self._build_clause_item(
            doc_name=doc_name,
            article_no="",
            article_title="前导条款",
            clause_no="",
            raw_content=raw,
            source_region=preamble_regions[0],
        )

    # ─── ClauseItem 构建 ─────────────────────────────────

    def _build_clause_item(
        self,
        doc_name: str,
        article_no: str,
        article_title: str,
        clause_no: str,
        raw_content: str,
        source_region: ContentRegion,
    ) -> ClauseItem:
        """构建单个 ClauseItem"""
        text = self._build_clause_text(
            doc_name, article_no, article_title, clause_no, raw_content,
        )

        return ClauseItem(
            clause_id="",  # 由 dispatch() 统一分配
            text=text,
            article_no=article_no,
            article_title=article_title,
            clause_no=clause_no,
            raw_content=raw_content,
            metadata={
                "doc_name": doc_name,
                "article_no": article_no,
                "article_title": article_title,
                "clause_no": clause_no,
                "page_num": source_region.page_num,
                "bbox": list(source_region.bbox),
                "source_region_id": source_region.region_id,
            },
        )

    @staticmethod
    def _build_clause_text(
        doc_name: str,
        article_no: str,
        article_title: str,
        clause_no: str,
        raw_content: str,
    ) -> str:
        """
        构建 clause text（与 law_chunker 格式对称）。

        法律侧:  法律名 | 编 | 章 | 第X条 | 正文
        合同侧:  合同名 | 第X条 标题 | 第N款 | 正文
        """
        segments: List[str] = []

        if doc_name:
            segments.append(doc_name)

        if article_no and article_title:
            segments.append(f"{article_no} {article_title}")
        elif article_no:
            segments.append(article_no)
        elif article_title:
            segments.append(article_title)

        if clause_no:
            segments.append(clause_no)

        path = " | ".join(segments)

        content = raw_content.strip()
        return f"{path} | {content}"


# ══════════════════════════════════════════════════════════
# 便捷函数
# ══════════════════════════════════════════════════════════

def dispatch_document(
    filepath: str,
    doc_name: str = "",
    use_mineru: bool = True,
) -> List[ClauseItem]:
    """
    端到端便捷函数: PDF 文件 → ClauseItem 列表。

    Args:
        filepath:    PDF 文件路径
        doc_name:    文档名称（为空则取文件名）
        use_mineru:  是否尝试使用 MinerU

    Returns:
        ClauseItem 列表
    """
    # 延迟导入避免循环依赖
    try:
        from ..ingestion.doc_parser import DocParser
    except ImportError:
        from ingestion.doc_parser import DocParser

    path = Path(filepath)
    if not doc_name:
        doc_name = path.stem

    parser = DocParser(use_mineru=use_mineru)
    dispatcher = ContractDispatcher()

    regions = parser.parse(str(path))
    return dispatcher.dispatch(regions, doc_name=doc_name)
