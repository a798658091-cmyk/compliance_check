"""
法条结构化分块器

分块策略：
- 以"条"为原子单位，不按 \\n 拆分（保持款与款之间的语义连贯）
- chunk text 完整拼接层级路径，让 embedding 编码层级上下文
  格式: "法律名 | 编名 | 章名 | 第X条 | 正文"
- 增量处理：基于文件 SHA256 哈希追踪，仅处理新增或内容变更的文件

用法:
    from ingestion.law_chunker import LawChunker

    chunker = LawChunker(laws_dir="data/laws", tracked_path="data/tracked_files.json")
    new_chunks = chunker.process_all()
"""

import json
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class LawChunk:
    """
    法条分块数据结构

    Attributes:
        chunk_id:  唯一标识，格式 "{法律名}__art_{条号}"
        text:      用于 embedding 的完整文本（含层级路径）
        metadata:  结构化元数据，可用于 ChromaDB 过滤
    """
    chunk_id: str
    text: str
    metadata: dict

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "metadata": self.metadata,
        }


class LawChunker:
    """
    法律 JSON 文件分块器

    遍历 parts → chapters → articles，为每条法条生成一个 LawChunk。
    """

    def __init__(self, laws_dir: str, tracked_path: str):
        """
        Args:
            laws_dir:    法律 JSON 文件所在目录
            tracked_path: 追踪文件路径（记录已处理文件的哈希值）
        """
        self.laws_dir = Path(laws_dir)
        self.tracked_path = Path(tracked_path)
        self._tracked: Dict[str, str] = {}  # {filename: sha256}
        self._load_tracked()

    # ─── 增量追踪 ───────────────────────────────────────

    def _load_tracked(self) -> None:
        """从磁盘加载已处理文件清单"""
        if self.tracked_path.exists():
            try:
                self._tracked = json.loads(
                    self.tracked_path.read_text(encoding="utf-8")
                )
                logger.info("已追踪文件: %d 个", len(self._tracked))
            except (json.JSONDecodeError, IOError) as e:
                logger.warning("追踪文件损坏，将全量重新处理: %s", e)
                self._tracked = {}

    def _save_tracked(self) -> None:
        """持久化已处理文件清单"""
        self.tracked_path.parent.mkdir(parents=True, exist_ok=True)
        self.tracked_path.write_text(
            json.dumps(self._tracked, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _compute_hash(filepath: Path) -> str:
        """计算文件 SHA256"""
        sha256 = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def get_new_or_changed_files(self) -> List[Path]:
        """
        增量检测：扫描 laws 目录，返回需要处理的 JSON 文件。

        Returns:
            新增或已变更的文件路径列表
        """
        if not self.laws_dir.exists():
            logger.warning("法律文件目录不存在: %s", self.laws_dir)
            return []

        json_files = sorted(self.laws_dir.glob("*.json"))
        if not json_files:
            logger.warning("法律文件目录为空: %s", self.laws_dir)
            return []

        pending: List[Path] = []
        for fp in json_files:
            fname = fp.name
            current_hash = self._compute_hash(fp)

            if fname not in self._tracked:
                logger.info("🆕 新文件: %s", fname)
                pending.append(fp)
            elif self._tracked[fname] != current_hash:
                logger.info("🔄 文件变更: %s", fname)
                pending.append(fp)
            else:
                logger.debug("✅ 跳过（未变更）: %s", fname)

        if not pending:
            logger.info("所有法律文件已是最新，无需处理")

        return pending

    def mark_processed(self, filepath: Path) -> None:
        """标记文件处理完成，写入哈希"""
        self._tracked[filepath.name] = self._compute_hash(filepath)
        self._save_tracked()

    # ─── JSON 解析 ───────────────────────────────────────

    def parse_law_json(self, filepath: Path) -> dict:
        """
        解析单个法律 JSON 文件。

        Raises:
            ValueError: JSON 格式错误或缺少必要字段
        """
        try:
            data = json.loads(filepath.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON 解析失败 [{filepath.name}]: {e}") from e

        if "title" not in data:
            raise ValueError(f"缺少 'title' 字段: {filepath.name}")

        return data

    # ─── 分块核心逻辑 ────────────────────────────────────

    @staticmethod
    def _normalize_article_no(article_no: str) -> str:
        """统一条号格式为 '第X条'"""
        article_no = article_no.strip()
        if not article_no.startswith("第"):
            article_no = f"第{article_no}条"
        elif not article_no.endswith("条"):
            article_no = f"{article_no}条"
        return article_no

    def _build_chunk_text(
        self,
        law_title: str,
        part_title: str,
        chapter_title: str,
        article_no: str,
        article_content: str,
    ) -> str:
        """
        构建 chunk 文本。

        格式: "法律名 | 编名 | 章名 | 第X条 | 正文"

        层级路径编码进 text 字段，让 embedding 能捕获法条的体系位置。
        正文中的 \\n 保留不拆，维持款与款之间的语义连贯。
        """
        article_label = self._normalize_article_no(article_no)
        content = article_content.strip()
        # 将多个连续换行归一化为单个 \\n
        while "\n\n\n" in content:
            content = content.replace("\n\n\n", "\n\n")

        path_segments = [law_title, part_title, chapter_title, article_label]
        path = " | ".join(seg for seg in path_segments if seg)

        return f"{path} | {content}"

    @staticmethod
    def _build_chunk_id(law_title: str, article_no: str) -> str:
        """生成唯一 chunk ID，避免特殊字符影响 ChromaDB"""
        safe_title = law_title.strip()
        safe_article = article_no.strip()
        # 保留中文和字母数字，替换空格
        raw = f"{safe_title}__art_{safe_article}"
        return raw

    def chunk_law(self, law_data: dict, source_filename: str) -> List[LawChunk]:
        """
        将一部法律的 JSON 数据拆分为 chunk 列表。

        遍历结构: parts → chapters → articles
        支持 subparts（节）但不要求必须存在。

        Args:
            law_data:         解析后的 JSON 字典
            source_filename:  源文件名，用于元数据记录

        Returns:
            LawChunk 列表
        """
        chunks: List[LawChunk] = []
        law_title = law_data.get("title", "")

        if not law_title:
            logger.warning("法律文件缺少标题，跳过: %s", source_filename)
            return chunks

        parts = law_data.get("parts", [])
        for part in parts:
            part_title = part.get("part_title", "")

            # subparts（节）——当前数据中通常为空，预留支持
            subparts = part.get("subparts", [])
            if subparts:
                # 如果有节，遍历 subparts → chapters
                for subpart in subparts:
                    subpart_title = subpart.get("subpart_title", "")
                    for chapter in subpart.get("chapters", []):
                        chunks.extend(
                            self._chunk_chapter(
                                law_title, part_title, chapter, source_filename,
                                subpart_title=subpart_title,
                            )
                        )
            else:
                # 无节，直接 parts → chapters
                for chapter in part.get("chapters", []):
                    chunks.extend(
                        self._chunk_chapter(
                            law_title, part_title, chapter, source_filename,
                        )
                    )

        logger.info("  📄 %s: %d 条", law_title, len(chunks))
        return chunks

    def _chunk_chapter(
        self,
        law_title: str,
        part_title: str,
        chapter: dict,
        source_filename: str,
        subpart_title: str = "",
    ) -> List[LawChunk]:
        """处理单个章节下的所有条文"""
        chunks: List[LawChunk] = []
        chapter_title = chapter.get("chapter_title", "")

        # 如果有 subpart_title，合入层级路径
        effective_part = part_title
        if subpart_title:
            effective_part = f"{part_title} / {subpart_title}" if part_title else subpart_title

        for article in chapter.get("articles", []):
            article_no = article.get("article_no", "")
            article_content = article.get("article_content", "")

            if not article_no or not article_content:
                continue

            chunk_text = self._build_chunk_text(
                law_title=law_title,
                part_title=effective_part,
                chapter_title=chapter_title,
                article_no=article_no,
                article_content=article_content,
            )

            chunk_id = self._build_chunk_id(law_title, article_no)

            chunks.append(LawChunk(
                chunk_id=chunk_id,
                text=chunk_text,
                metadata={
                    "law_title": law_title,
                    "part_title": part_title,
                    "subpart_title": subpart_title,
                    "chapter_title": chapter_title,
                    "article_no": self._normalize_article_no(article_no),
                    "source_file": source_filename,
                    "chunk_type": "article",
                },
            ))

        return chunks

    # ─── 主入口 ──────────────────────────────────────────

    def process_all(self) -> List[LawChunk]:
        """
        增量处理所有法律文件。

        仅处理新增或内容变更的文件，已处理的文件跳过。

        Returns:
            本次新生成的 LawChunk 列表（未变更的文件不返回已有 chunk）
        """
        pending_files = self.get_new_or_changed_files()

        if not pending_files:
            return []

        all_new_chunks: List[LawChunk] = []

        for fp in pending_files:
            logger.info("处理文件: %s", fp.name)
            try:
                law_data = self.parse_law_json(fp)
                chunks = self.chunk_law(law_data, fp.name)
                all_new_chunks.extend(chunks)
                self.mark_processed(fp)
            except ValueError as e:
                logger.error("跳过 %s: %s", fp.name, e)
                continue

        logger.info(
            "总计: %d 个文件 → %d 个新 chunk",
            len(pending_files),
            len(all_new_chunks),
        )
        return all_new_chunks


def chunk_laws(
    laws_dir: str = "data/laws",
    tracked_path: str = "data/tracked_files.json",
) -> List[LawChunk]:
    """
    便捷函数：增量分块所有法律文件。

    Args:
        laws_dir:     法律 JSON 文件目录
        tracked_path: 增量追踪文件路径

    Returns:
        新增/变更的 LawChunk 列表
    """
    chunker = LawChunker(laws_dir=laws_dir, tracked_path=tracked_path)
    return chunker.process_all()