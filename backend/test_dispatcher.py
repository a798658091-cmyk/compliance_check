"""
快速测试: 合同文本 → ContentRegion（模拟 MinerU 输出）→ ClauseItem 列表
"""
import sys
sys.path.insert(0, "d:/c++项目/compliance_check/backend")

# 手动构造 ContentRegion 列表（模拟 MinerU 输出）
from ingestion.doc_parser import ContentRegion
from agents.dispatcher import ContractDispatcher

TEXT = """房屋租赁合同（范本）

出租方（简称"甲方"）：
承租方（简称"乙方"）：
根据《中华人民共和国民法典》等相关法律、法规的规定，甲、乙双方在平等、自愿的基础上，现就乙方向甲方承租房屋的相关事宜达成如下协议，以资共同遵守。
第一条 一般条款
甲方将位于                                      (以下简称"租赁房屋"）出租给乙方从事合法的相关经营活动。经双方确认，在本租赁合同签订时，房屋均以现状勘查为准。
租赁房屋总面积：       （该面积以租赁房屋实际面积为准，乙方对此无异议）。
租赁房屋用途：         （未经甲方书面同意乙方不得将租赁房屋用于其他用途）。
第二条 租赁期限
1、本合同约定的租赁期限为   年，自      年   月   日起至     年
  月    日止。
2、乙方在履行本合同过程中曾拖欠租金、水电费、卫生费、物业费等其他费用的，不得享有优先承租权。
3、乙方在租赁期间应当合法经营，合理使用租赁物，若经营相关活动的，经营的相关证件由乙方自行负责办理，乙方经营的项目应符合当地法规制度的要求并征得相关主管部门的同意，否则由此造成的损失由乙方自行承担，并承担由此给甲方带来的损失，甲方不负任何连带责任。
第三条 租金计算及支付方式
1、租赁房屋每月包干租金为人民币：                          。年租金为人民币:                              。租金从第二年度开始较上一个年度递增5%，第三年度较第二年度租金递增5%，以此类推递增5%。租金以现金转账的方式支付，乙方不得以任何理由延交租金，逾期甲方有权向乙方自逾期之日起每天按实欠租金的千分之三加收滞纳金，超过15日未交清可视为违约，甲方有权继续追收所欠的租金，并有权切断水源、电源。如乙方逾期超过15日未交清租金的，则甲方可终止本合同。
2、租金每年结算一次，乙方应于签订本合同之日起 5日内将第一年度的租金一次性缴交到甲方指定账户；乙方应于年度期满前一个月预交下一年度租金。
3、甲方租金收款银行账户信息：
户名：龙岩市永定区宏辉城市建设发展有限公司
账号：173010100100045098
开户行：兴业银行永定支行"""


def build_regions_from_text(text: str):
    """模拟 MinerU：按行拆分，启发式标注类型"""
    regions = []
    region_id = 0
    body_font = 10.0
    heading_font = 14.0

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        # 启发式类型标注（模拟 MinerU 的输出）
        if line.startswith("第") and "条" in line[:15]:
            rtype = "heading"
            font_size = heading_font
            is_bold = True
        elif len(line) > 3 and line[0].isdigit() and "、" in line[:6]:
            rtype = "list_item"
            font_size = body_font + 1
            is_bold = False
        else:
            rtype = "paragraph"
            font_size = body_font
            is_bold = False

        regions.append(ContentRegion(
            region_id=region_id,
            type=rtype,
            text=line,
            page_num=1,
            font_size=font_size,
            is_bold=is_bold,
        ))
        region_id += 1

    return regions


if __name__ == "__main__":
    regions = build_regions_from_text(TEXT)

    print("=" * 70)
    print("  ContentRegion 列表（模拟 MinerU 输出）")
    print("=" * 70)
    for r in regions:
        tag = {"heading": "[H]", "list_item": "[L]", "paragraph": "[P]"}.get(r.type, "[?]")
        preview = r.text[:100] + "..." if len(r.text) > 100 else r.text
        print(f"  {tag} id={r.region_id:02d} font={r.font_size}pt bold={r.is_bold} | {preview}")

    # ─── 分派 ───
    dispatcher = ContractDispatcher()
    clauses = dispatcher.dispatch(regions, doc_name="房屋租赁合同（范本）")

    print()
    print("=" * 70)
    print(f"  ClauseItem 列表（共 {len(clauses)} 条）")
    print("=" * 70)
    for c in clauses:
        print(f"  [{c.clause_id}] {c.article_no} / {c.clause_no}")
        print(f"    标题: {c.article_title}")
        print(f"    内容: {c.raw_content[:120]}{'...' if len(c.raw_content) > 120 else ''}")
        print(f"    text: {c.text[:150]}{'...' if len(c.text) > 150 else ''}")
        print()
