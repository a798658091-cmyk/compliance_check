"""
测试 doc_parser + dispatcher 全流程

用法:
    cd backend
    python test_pipeline.py                    # 测试 PDF
    python test_pipeline.py --txt              # 测试 TXT 文件
"""
import sys
import os
from pathlib import Path

# 确保 backend 目录在 sys.path 中
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ingestion.doc_parser import DocParser, ContentRegion
from agents.dispatcher import ContractDispatcher


def print_regions(regions: list):
    """打印 ContentRegion 列表"""
    print("=" * 70)
    print(f"  ContentRegion 列表（共 {len(regions)} 个区域）")
    print("=" * 70)
    type_tags = {
        "heading":   "[H] 标题",
        "list_item": "[L] 列表",
        "paragraph": "[P] 正文",
        "table":     "[T] 表格",
        "image":     "[I] 图片",
    }
    for r in regions:
        tag = type_tags.get(r.type, f"[?] {r.type}")
        font = f"{r.font_size}pt" if r.font_size else "?"
        bold = "+B" if r.is_bold else ""
        preview = r.text[:90] + "..." if len(r.text) > 90 else r.text
        print(f"  {tag} p{r.page_num} {font}{bold} | {preview}")
    print()


def print_clauses(clauses: list):
    """打印 ClauseItem 列表"""
    print("=" * 70)
    print(f"  ClauseItem 列表（共 {len(clauses)} 款）")
    print("=" * 70)
    for c in clauses:
        loc = f"{c.article_no}"
        if c.clause_no:
            loc += f" / {c.clause_no}"
        print(f"  [{c.clause_id}] {loc}")
        print(f"    内容预览: {c.raw_content[:100]}{'...' if len(c.raw_content) > 100 else ''}")
        print(f"    text长度:  {len(c.text)} 字符")
        print(f"    元数据:    page={c.metadata.get('page_num')}, bbox={c.metadata.get('bbox')}")
        print()


def main():
    # 确定测试文件
    use_txt = "--txt" in sys.argv
    data_dir = Path(__file__).resolve().parent.parent / "data" / "test_docs"

    if use_txt:
        test_file = data_dir / "房屋租赁合同_范本.txt"
    else:
        test_file = data_dir / "《租赁合同》（格式合同）.pdf"

    if not test_file.exists():
        print(f"❌ 文件不存在: {test_file}")
        print(f"   目录内容: {list(data_dir.glob('*'))}")
        sys.exit(1)

    print(f"📄 测试文件: {test_file.name}")
    print(f"   大小:      {test_file.stat().st_size:,} 字节")
    print()

    # ── 步骤 1: 解析 ──
    print("[1/2] 解析文档...")
    parser = DocParser(use_mineru=False)  # MinerU 未安装，使用 pdfplumber 回退
    try:
        regions = parser.parse(str(test_file))
    except Exception as e:
        print(f"❌ 解析失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print_regions(regions)

    # ── 步骤 2: 拆分 ──
    print("[2/2] 拆分条款...")
    dispatcher = ContractDispatcher()
    clauses = dispatcher.dispatch(regions, doc_name=test_file.stem)

    print_clauses(clauses)

    # ── 结果汇总 ──
    print("=" * 70)
    print(f"  完成: {len(regions)} 个区域 → {len(clauses)} 款")
    print("=" * 70)


if __name__ == "__main__":
    main()
