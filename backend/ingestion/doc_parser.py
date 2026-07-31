"""
文档解析器：将 PDF 解析为结构化区域列表

基于 MinerU 的结构化解析能力，将 PDF 拆分为带类型标注的内容区域
（段落 / 标题 / 列表项 / 表格 / 图片），而非对原始文本做正则匹配。

MinerU 集成方式（优先级从高到低）:
  1. Python API  — 直接在进程中调用 magic_pdf
  2. CLI 子进程  — subprocess 调用 magic-pdf 命令
  3. 纯文本回退  — MinerU 不可用时，按自然段落解析

每个区域都带有页面位置、字体属性，dispatcher 可以据此识别条款层级。
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# 数据结构
# ══════════════════════════════════════════════════════════

@dataclass
class ContentRegion:
    """
    MinerU 解析出的一个文档区域。

    每个区域代表文档中的一个语义块——可能是一个段落、
    一个标题、一个列表项、一张表格等。区域之间按阅读顺序排列。

    Attributes:
        region_id:  区域内唯一编号（从 0 开始）
        type:       区域类型，取值为 MinerU 定义的类别:
                    'paragraph' | 'heading' | 'list_item' |
                    'table' | 'image' | 'header' | 'footer'
        text:       区域内的文本内容（表格区域为结构化文本）
        page_num:   所在页码（从 1 开始）
        bbox:       边界框 (x0, y0, x1, y1)，用于判断阅读顺序
        font_size:  主要字体大小（pt），用于识别标题层级
        is_bold:    是否加粗
        level:      标题层级（1=条, 2=款, 0=正文），由 dispatcher 填充
    """
    region_id: int
    type: str
    text: str
    page_num: int = 1
    bbox: Tuple[float, float, float, float] = (0, 0, 0, 0)
    font_size: Optional[float] = None
    is_bold: bool = False
    level: int = 0  # 0=正文, 1=条级标题, 2=款级标题


# ══════════════════════════════════════════════════════════
# DocParser
# ══════════════════════════════════════════════════════════

class DocParser:
    """
    文档解析器。

    用法:
        parser = DocParser()
        regions = parser.parse("contract.pdf")

        for r in regions:
            print(f"[{r.type}] p{r.page_num} {r.font_size}pt {r.text[:50]}...")
    """

    # MinerU 区域类型 → 标准化类型 的映射
    TYPE_MAP = {
        "text": "paragraph",
        "para": "paragraph",
        "paragraph": "paragraph",
        "title": "heading",
        "heading": "heading",
        "section": "heading",
        "list": "list_item",
        "list_item": "list_item",
        "table": "table",
        "image": "image",
        "figure": "image",
        "header": "header",
        "footer": "footer",
    }

    def __init__(self, use_mineru: bool = True):
        """
        Args:
            use_mineru: 是否尝试使用 MinerU；False 则直接用纯文本回退
        """
        self.use_mineru = use_mineru

    # ─── 公共接口 ───────────────────────────────────────

    def parse(self, filepath: str) -> List[ContentRegion]:
        """
        解析文档文件，返回结构化区域列表。

        支持 PDF（MinerU → pdfplumber → PyMuPDF）和 TXT 文件。

        按优先级尝试旧版 MinerU Python API → 新/旧版 CLI → 纯文本回退。
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {filepath}")

        suffix = path.suffix.lower()
        if suffix not in (".pdf", ".txt"):
            raise ValueError(f"仅支持 PDF/TXT 文件，收到: {path.suffix}")

        logger.info("解析文档: %s", path.name)

        # TXT 文件直接走纯文本解析
        if suffix == ".txt":
            return self._parse_plain_text(path)

        # PDF 文件尝试 MinerU
        if self.use_mineru:
            regions = self._parse_with_mineru_api(path)
            if regions:
                return regions
            regions = self._parse_with_mineru_cli(path)
            if regions:
                return regions
            logger.warning("MinerU 不可用，回退到纯文本解析")

        return self._parse_plain_text(path)

    # ─── MinerU Python API ───────────────────────────────

    def _parse_with_mineru_api(self, path: Path) -> List[ContentRegion]:
        """
        通过 MinerU Python API 解析。

        MinerU 的 Python API 调用链（参考 magic_pdf 源码）:
          1. 配置模型环境
          2. 创建 UNIPipe / AutoPipe
          3. pipe.parse() → 中间 JSON
          4. 从中间 JSON 提取 content_list → ContentRegion 列表
        """
        try:
            import magic_pdf.model as model_config
            model_config.__use_inside__ = True

            from magic_pdf.pipe.UNIPipe import UNIPipe
            from magic_pdf.rw.DiskReaderWriter import DiskReaderWriter
            from magic_pdf.pipe.OCRPipe import OCRPipe
            from magic_pdf.pipe.TxtPipe import TxtPipe
        except ImportError:
            logger.debug("magic_pdf Python API 不可用")
            return []

        try:
            # MinerU 需要一个临时工作目录
            with tempfile.TemporaryDirectory() as tmpdir:
                pdf_bytes = path.read_bytes()
                local_image_dir = Path(tmpdir) / "images"
                local_md_dir = Path(tmpdir)

                # 创建读写器
                image_writer = DiskReaderWriter(local_image_dir)
                md_writer = DiskReaderWriter(local_md_dir)

                # 判断用 OCR 还是文本模式
                pdf_name = path.stem
                jso_useful_key = {"_pdf_type": "", "model_list": []}

                # 先用 TXT 模式尝试（速度快，适合文字型 PDF）
                pipe = UNIPipe(
                    pdf_bytes, jso_useful_key, image_writer, is_debug=False
                )
                pipe.pipe_classify()
                if pipe.pdf_type == "txt":
                    pipe = TxtPipe(pdf_bytes, jso_useful_key, image_writer)
                else:
                    pipe = OCRPipe(pdf_bytes, jso_useful_key, image_writer)

                pipe.pipe_parse()
                pipe.pipe_mk_uni_format(Path(tmpdir) / "content_list.json", md_writer)

                # 读取生成的结构化内容列表
                content_list_path = Path(tmpdir) / "content_list.json"
                if content_list_path.exists():
                    raw_regions = json.loads(content_list_path.read_text("utf-8"))
                    return self._normalize_regions(raw_regions)

        except Exception as e:
            logger.warning("MinerU Python API 解析失败: %s", e)

        return []

    # ─── MinerU CLI ──────────────────────────────────────

    def _parse_with_mineru_cli(self, path: Path) -> List[ContentRegion]:
        """
        通过 MinerU 命令行解析。

        同时兼容：
          - MinerU 2.x/3.x: mineru -p input.pdf -o output_dir -b pipeline
          - 旧版 Magic-PDF: magic-pdf -p input.pdf -o output_dir

        新版隔离环境默认位置为项目根目录下的
        .venv-mineru/Scripts/mineru.exe，也可通过 MINERU_CLI 指定。
        """
        command_info = self._find_mineru_cli()
        if not command_info:
            logger.debug("mineru / magic-pdf CLI 均不可用")
            return []
        executable, cli_kind = command_info

        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                command = [
                    executable,
                    "-p", str(path.absolute()),
                    "-o", tmpdir,
                    "-m", "auto",
                ]
                if cli_kind == "mineru":
                    command.extend(
                        ["-b", os.getenv("MINERU_BACKEND", "pipeline")]
                    )

                timeout_seconds = int(
                    os.getenv("MINERU_TIMEOUT_SECONDS", "1800")
                )
                logger.info(
                    "使用 MinerU CLI: %s (backend=%s)",
                    executable,
                    (
                        os.getenv("MINERU_BACKEND", "pipeline")
                        if cli_kind == "mineru"
                        else "legacy"
                    ),
                )
                cli_env = os.environ.copy()
                # MinerU 的异常追踪会打印整个进程环境。只给它保留解析
                # 所需配置，移除与合同审查 API 有关的密钥，避免失败日志
                # 意外带出敏感信息。
                secret_markers = (
                    "API_KEY",
                    "APIKEY",
                    "TOKEN",
                    "SECRET",
                    "PASSWORD",
                )
                for env_name in list(cli_env):
                    if any(
                        marker in env_name.upper()
                        for marker in secret_markers
                    ):
                        cli_env.pop(env_name, None)
                if cli_kind == "mineru":
                    project_root = Path(__file__).resolve().parents[2]
                    # Windows 下部分原生模型组件无法读取包含中文的虚拟
                    # 环境路径；默认使用同盘符根目录下的纯 ASCII 缓存。
                    if os.name == "nt":
                        cli_env.setdefault(
                            "MINERU_MODEL_SOURCE", "modelscope"
                        )
                        cli_env.setdefault(
                            "MODELSCOPE_CACHE",
                            str(
                                Path(project_root.anchor)
                                / "mineru_compliance_cache"
                            ),
                        )
                    # 新版 CLI 会临时启动本地 mineru-api。某些开发环境设置
                    # 了全局 HTTP 代理，若未排除 localhost，健康检查会被
                    # 代理转发并返回 502。
                    no_proxy = cli_env.get("NO_PROXY", "")
                    local_hosts = {"127.0.0.1", "localhost"}
                    configured_hosts = {
                        value.strip()
                        for value in no_proxy.split(",")
                        if value.strip()
                    }
                    cli_env["NO_PROXY"] = ",".join(
                        sorted(configured_hosts | local_hosts)
                    )
                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=timeout_seconds,
                    env=cli_env,
                )
                if result.returncode != 0:
                    details = (result.stderr or result.stdout).strip()
                    logger.warning(
                        "MinerU CLI 失败（exit=%d）: %s",
                        result.returncode,
                        details[-1000:],
                    )
                    return []

                # 不同 MinerU 版本的目录层级不同，以结构化文件名兜底查找。
                candidates = sorted(
                    Path(tmpdir).rglob("*_content_list.json")
                )
                if not candidates:
                    candidates = sorted(Path(tmpdir).rglob("content_list.json"))
                if not candidates:
                    logger.warning("MinerU 成功退出，但未找到 content_list.json")
                    return []
                content_json = candidates[0]

                raw_regions = json.loads(content_json.read_text("utf-8"))
                if not isinstance(raw_regions, list):
                    logger.warning(
                        "MinerU content_list 格式异常：应为列表，实际为 %s",
                        type(raw_regions).__name__,
                    )
                    return []
                return self._normalize_regions(raw_regions)

            except subprocess.TimeoutExpired:
                logger.warning("magic-pdf CLI 超时")
            except Exception as e:
                logger.warning("MinerU CLI 解析失败: %s", e)

        return []

    @staticmethod
    def _find_mineru_cli() -> Optional[Tuple[str, str]]:
        """
        查找 MinerU CLI。

        Returns:
            (可执行文件路径, "mineru" | "magic-pdf")；不可用时返回 None。
        """
        project_root = Path(__file__).resolve().parents[2]
        external_runtime = (
            Path(project_root.anchor)
            / "mineru_compliance_runtime"
            / "Scripts"
            / "mineru.exe"
        )
        configured = os.getenv("MINERU_CLI", "").strip().strip('"')
        candidates: list[Tuple[Optional[str], str]] = [
            (configured or None, "mineru"),
            (str(external_runtime), "mineru"),
            (
                str(
                    project_root
                    / ".venv-mineru"
                    / "Scripts"
                    / "mineru.exe"
                ),
                "mineru",
            ),
            (
                str(
                    project_root
                    / ".venv-mineru312"
                    / "Scripts"
                    / "mineru.exe"
                ),
                "mineru",
            ),
            (shutil.which("mineru"), "mineru"),
            (shutil.which("magic-pdf"), "magic-pdf"),
        ]

        seen: set[str] = set()
        for executable, cli_kind in candidates:
            if not executable:
                continue
            normalized = os.path.normcase(os.path.abspath(executable))
            if normalized in seen or not Path(executable).is_file():
                continue
            seen.add(normalized)
            try:
                version_flag = "-v" if cli_kind == "mineru" else "--version"
                result = subprocess.run(
                    [executable, version_flag],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=30,
                )
                if result.returncode == 0:
                    return executable, cli_kind
            except (OSError, subprocess.TimeoutExpired):
                continue
        return None

    # ─── 纯文本回退 ─────────────────────────────────────

    def _parse_plain_text(self, path: Path) -> List[ContentRegion]:
        """
        纯文本解析：逐行读取 → 分类 → 合并 PDF 续行。

        在没有 MinerU 的情况下模拟其输出:
          - 检测 '第X条' 行为 heading（条级标题）
          - 检测 '数字+、' 行为 list_item（款级列表项）
          - 其余为 paragraph
          - 过滤页码/分隔线等噪声
          - 合并不以句号结尾的 PDF 续行
        """
        lines = self._extract_lines(path)
        if not lines:
            logger.warning("无法从文档中提取文本: %s", path.name)
            return []

        # 步骤 1: 逐行分类，过滤噪声
        raw_regions: List[ContentRegion] = []
        region_id = 0

        for line in lines:
            content = line.strip()
            if not content:
                continue

            rtype = self._classify_line_type(content)
            if rtype is None:  # 噪声行
                continue

            raw_regions.append(ContentRegion(
                region_id=region_id,
                type=rtype,
                text=content,
                page_num=1,
                font_size=None,
                is_bold=(rtype == "heading"),
            ))
            region_id += 1

        # 步骤 2: 合并 PDF 续行
        # PDF 换行常把一句拆成多行。不以 。！？结尾的 paragraph 行，
        # 合并到前一个同类型 paragraph 中。
        merged_regions: List[ContentRegion] = []
        SENTENCE_ENDS = frozenset("。！？.!")

        for r in raw_regions:
            # heading 和 list_item 不参与合并（保持独立作为结构锚点）
            if r.type in ("heading", "list_item"):
                merged_regions.append(r)
                continue

            # paragraph: 检查是否应合并到前一个
            if (merged_regions
                    and merged_regions[-1].type == "paragraph"
                    and merged_regions[-1].text
                    and not merged_regions[-1].text[-1] in SENTENCE_ENDS):
                # 前一行不以句号结尾 → 续行，合并
                merged_regions[-1].text += "\n" + r.text
            else:
                merged_regions.append(r)

        logger.info(
            "纯文本解析: %d 行 → %d 个区域 (H:%d L:%d P:%d) [已过滤噪声+合并续行]",
            len(lines),
            len(merged_regions),
            sum(1 for r in merged_regions if r.type == "heading"),
            sum(1 for r in merged_regions if r.type == "list_item"),
            sum(1 for r in merged_regions if r.type == "paragraph"),
        )
        return merged_regions

    @staticmethod
    def _classify_line_type(line: str) -> Optional[str]:
        """
        启发式判断单行文本的区域类型。

        规则（按优先级）:
          0. 噪声行（页码/分隔符）→ 返回 None，过滤掉
          1. 以 "第" 开头 + 包含 "条" 且较短 → heading
          2. 以 "数字+、" 开头（如 "1、"）→ list_item
          3. 以 "（数字）" 开头（如 "（一）"）→ list_item
          4. 否则 → paragraph

        注意: 这些规则是 MinerU 不可用时的回退方案。
              MinerU 可用时区域类型由其版面分析决定，不走此路径。
        """
        stripped = line.strip()

        # 规则 0: 噪声行 — 页码、分隔线、纯数字行
        if DocParser._is_noise_line(stripped):
            return None

        # 规则 1: "第X条 ..." → heading
        if (stripped.startswith("第")
                and "条" in stripped[:20]
                and len(stripped) < 80):
            return "heading"

        # 规则 2: "N、" 开头（1-99）→ list_item
        if len(stripped) > 2:
            first_char = stripped[0]
            if first_char.isdigit() and "、" in stripped[:6]:
                return "list_item"
            # 中文数字列表 "一、" "二、" 但没有 "条" 关键字
            cn_nums = "一二三四五六七八九十"
            if first_char in cn_nums and len(stripped) > 1 and stripped[1] == "、":
                # "一、" 可能是条也可能是款，看长度
                if len(stripped) < 60:
                    return "list_item"

        # 规则 3: "（N）" 开头 → list_item
        if stripped.startswith("（") and len(stripped) > 2:
            if stripped[1] in "一二三四五六七八九十" and stripped[2:4].startswith("）"):
                return "list_item"

        return "paragraph"

    @staticmethod
    def _is_noise_line(line: str) -> bool:
        """检测噪声行：页码、分隔线、纯数字/符号"""
        if not line:
            return True
        # 页码标记: " - 1 -", "- 2 -", "- 6 -" 等
        if line.strip().startswith("-") and len(line.strip()) <= 8:
            core = line.strip().strip("-").strip()
            if core.isdigit():
                return True
        # 纯数字行（单行页码）
        if line.strip().isdigit() and len(line.strip()) <= 4:
            return True
        # 纯分隔符行
        if set(line.strip()) <= {"-", "=", "*", "_", "·", " "}:
            return True
        return False

    @staticmethod
    def _extract_lines(path: Path) -> List[str]:
        """
        按行提取文档文本。

        PDF: pdfplumber 逐页逐行提取
        TXT: 直接按行读取
        """
        suffix = path.suffix.lower()

        # TXT 文件
        if suffix == ".txt":
            try:
                return path.read_text(encoding="utf-8").split("\n")
            except UnicodeDecodeError:
                return path.read_text(encoding="gbk").split("\n")

        # PDF 文件 — pdfplumber
        try:
            import pdfplumber
            lines: List[str] = []
            with pdfplumber.open(str(path)) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        # 按行拆分，过滤纯空白行
                        page_lines = text.split("\n")
                        lines.extend(page_lines)
            return lines
        except ImportError:
            pass
        except Exception as e:
            logger.debug("pdfplumber 逐行提取失败: %s", e)

        # PDF 文件 — PyMuPDF 回退
        try:
            import fitz
            lines: List[str] = []
            doc = fitz.open(str(path))
            for page in doc:
                text = page.get_text()
                if text:
                    lines.extend(text.split("\n"))
            doc.close()
            return lines
        except ImportError:
            pass
        except Exception as e:
            logger.debug("PyMuPDF 逐行提取失败: %s", e)

        # 最后回退：直接按文件读取
        try:
            return path.read_text(encoding="utf-8").split("\n")
        except UnicodeDecodeError:
            return path.read_text(encoding="gbk").split("\n")

    # ─── 旧版 _extract_text_fallback（保留兼容）─────────

    @staticmethod
    def _extract_text_fallback(path: Path) -> str:
        """
        回退文本提取，按优先级尝试:
          pdfplumber → PyMuPDF → 直接读（纯文本文件）
        """
        # 0. 纯文本文件直接读取
        if path.suffix.lower() == ".txt":
            try:
                return path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                return path.read_text(encoding="gbk")

        # 1. pdfplumber（中文支持最好）
        try:
            import pdfplumber
            with pdfplumber.open(str(path)) as pdf:
                pages = [p.extract_text() or "" for p in pdf.pages]
            return "\n\n".join(pages)
        except ImportError:
            pass
        except Exception as e:
            logger.debug("pdfplumber 提取失败: %s", e)

        # 2. PyMuPDF（速度快）
        try:
            import fitz
            doc = fitz.open(str(path))
            pages = [page.get_text() for page in doc]
            doc.close()
            return "\n\n".join(pages)
        except ImportError:
            pass
        except Exception as e:
            logger.debug("PyMuPDF 提取失败: %s", e)

        # 3. 纯文本文件
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return path.read_text(encoding="gbk")

    # ─── 标准化 ─────────────────────────────────────────

    def _normalize_regions(self, raw_list: list) -> List[ContentRegion]:
        """
        将 MinerU 输出的原始区域列表标准化为 ContentRegion 列表。

        MinerU content_list 每个元素的典型结构:
          {
            "type": "text" | "title" | "list" | "table" | "image" | ...,
            "text": "...",
            "bbox": [x0, y0, x1, y1],
            "page_num": 1,
            "level": 0 | 1 | 2 | ...,
            "font": {...}
          }
        """
        regions: List[ContentRegion] = []

        for i, raw in enumerate(raw_list):
            raw_type = raw.get("type", "")
            rtype = self.TYPE_MAP.get(raw_type, "paragraph")

            # 新版 MinerU 的标题可能仍以 text 类型输出，用 text_level
            # 标识层级；将其恢复为 heading 供 dispatcher 使用。
            text_level = raw.get("text_level")
            if raw_type == "text" and isinstance(text_level, int):
                if text_level > 0:
                    rtype = "heading"

            text = raw.get("text")
            if text is None and raw_type == "table":
                text = raw.get("table_body", "")
            if text is None:
                text = ""
            if not isinstance(text, str):
                text = str(text)
            stripped_text = text.strip()

            # MinerU pipeline 有时会把页脚页码作为普通 text 输出。
            if self._is_noise_line(stripped_text):
                continue

            article_marker_end = (
                stripped_text.find("条") + 1
                if stripped_text.startswith("第")
                and "条" in stripped_text[:20]
                else 0
            )

            # 文档主标题会被 MinerU 标记为 title，但它不是合同的“条”。
            if rtype == "heading" and not article_marker_end:
                rtype = "paragraph"

            # 新版 pipeline 未必把数字编号项标成 list；沿用回退解析
            # 的轻量分类规则恢复款级结构。
            if (
                rtype == "paragraph"
                and self._classify_line_type(stripped_text) == "list_item"
            ):
                rtype = "list_item"

            # 跳过无内容的非文本区域
            if rtype in ("image", "header", "footer") and not stripped_text:
                continue

            # 提取字体信息
            font_size = None
            is_bold = False
            font_info = raw.get("font") or raw.get("fonts") or {}
            if isinstance(font_info, dict):
                font_size = font_info.get("size")
                is_bold = font_info.get("is_bold", False)
            elif isinstance(font_info, list) and font_info:
                font_size = font_info[0].get("size")
                is_bold = font_info[0].get("is_bold", False)

            # bbox
            bbox_raw = raw.get("bbox", [0, 0, 0, 0])
            bbox = tuple(bbox_raw) if len(bbox_raw) == 4 else (0, 0, 0, 0)

            page_num = raw.get("page_num")
            if page_num is None:
                page_idx = raw.get("page_idx")
                page_num = (
                    page_idx + 1
                    if isinstance(page_idx, int)
                    else 1
                )

            common_region = {
                "type": rtype,
                "page_num": page_num,
                "bbox": bbox,
                "font_size": font_size,
                "is_bold": is_bold,
                "level": raw.get("level") or text_level or 0,
            }

            # 某些格式合同会把“第X条”和紧随其后的整段正文识别成
            # 一个普通 text。拆成标题锚点和正文，避免下一条被并入
            # 上一条；二者保留同一粗粒度 bbox。
            if rtype == "paragraph" and article_marker_end:
                heading_text = stripped_text[:article_marker_end]
                body_text = stripped_text[article_marker_end:].strip()
                regions.append(ContentRegion(
                    region_id=len(regions),
                    text=heading_text,
                    **{
                        **common_region,
                        "type": "heading",
                        "level": 1,
                    },
                ))
                if body_text:
                    regions.append(ContentRegion(
                        region_id=len(regions),
                        text=body_text,
                        **{
                            **common_region,
                            "type": "paragraph",
                            "level": 0,
                        },
                    ))
                continue

            regions.append(ContentRegion(
                region_id=len(regions),
                text=text,
                **common_region,
            ))

        logger.info("MinerU 解析: %d 个区域", len(regions))
        return regions
