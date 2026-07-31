from __future__ import annotations

import unittest

from backend.agents.dispatcher import ContractDispatcher
from backend.eval.benchmark import (
    CaseEvaluation,
    _assign_cases_one_to_one,
    _evaluate_case,
    _match_case,
    _retrieval_case_evaluation,
    _status_classification_metrics,
    evaluate_report,
)
from backend.ingestion.doc_parser import ContentRegion


class BenchmarkMatchingTest(unittest.TestCase):
    def test_anchor_and_point_keyword_match_stable_ids(self) -> None:
        case = {
            "case_id": "demo_001",
            "clause_anchor": "每天按欠款的千分之三支付违约金",
            "point_keywords": ["千分之三", "违约金"],
            "expected_status": "RISK_FOUND",
            "expected_actions": ["MODIFY"],
            "acceptable_articles": ["第五百八十五条"],
            "article_required": True,
        }
        results = [
            {
                "result_id": "result_changed_after_parser_update",
                "clause": {
                    "raw_content": "承租人每天按欠款的千分之三支付违约金。"
                },
                "review_point": {
                    "point": "日千分之三违约金",
                    "legal_query": "违约金是否过高",
                },
                "risk_result": {
                    "status": "RISK_FOUND",
                    "evidence": [{"article": "《民法典》第五百八十五条"}],
                    "suggestion": {"action": "MODIFY"},
                },
                "final_status": "RISK_FOUND",
                "final_decision": {
                    "status": "RISK_FOUND",
                    "suggestion": {"action": "MODIFY"},
                },
            }
        ]

        matched, score = _match_case(case, results)
        self.assertIs(matched, results[0])
        evaluated = _evaluate_case(case, matched, score)
        self.assertTrue(evaluated.acceptable_status_correct)
        self.assertTrue(evaluated.article_correct)
        self.assertTrue(evaluated.action_correct)

    def test_one_prediction_cannot_recall_two_reference_points(self) -> None:
        cases = [
            {
                "case_id": "demo_001",
                "clause_anchor": "逾期付款",
                "point_keywords": ["违约金"],
            },
            {
                "case_id": "demo_002",
                "clause_anchor": "逾期付款",
                "point_keywords": ["解除合同"],
            },
        ]
        results = [
            {
                "clause": {"raw_content": "逾期付款时应支付违约金。"},
                "review_point": {"point": "逾期付款违约金"},
            }
        ]
        assignments = _assign_cases_one_to_one(cases, results)
        self.assertEqual(1, len(assignments))

    def test_status_macro_f1_exposes_class_bias(self) -> None:
        cases = []
        for index, expected in enumerate(
            ["RISK_FOUND", "NO_RISK", "INSUFFICIENT_EVIDENCE"]
        ):
            cases.append(
                CaseEvaluation(
                    case_id=f"case_{index}",
                    matched=True,
                    match_score=1.0,
                    result_id=f"result_{index}",
                    expected_status=expected,
                    acceptable_statuses=[expected],
                    actual_status="INSUFFICIENT_EVIDENCE",
                    strict_status_correct=expected == "INSUFFICIENT_EVIDENCE",
                    acceptable_status_correct=expected == "INSUFFICIENT_EVIDENCE",
                    expected_actions=[],
                    actual_action=None,
                    action_correct=None,
                    article_required=False,
                    acceptable_articles=[],
                    actual_articles=[],
                    article_correct=None,
                    forbidden_articles=[],
                    forbidden_article_hits=[],
                    rationale="",
                )
            )
        per_class, macro_f1 = _status_classification_metrics(cases)
        self.assertEqual(0.0, per_class["RISK_FOUND"]["f1"])
        self.assertLess(macro_f1 or 0.0, 0.5)

    def test_rag_hit_recall_and_mrr_use_retriever_ranking(self) -> None:
        case = {
            "case_id": "rag_001",
            "acceptable_articles": ["第五百八十五条"],
        }
        result = {
            "retrieval_result": {
                "hits": [
                    {"article_no": "第七百二十二条"},
                    {"article_no": "第五百八十五条"},
                ]
            }
        }
        evaluated = _retrieval_case_evaluation(case, result)
        self.assertIsNotNone(evaluated)
        self.assertFalse(evaluated["hit_at_1"])
        self.assertTrue(evaluated["hit_at_3"])
        self.assertEqual(1.0, evaluated["recall_at_3"])
        self.assertEqual(0.5, evaluated["reciprocal_rank"])

    def test_reviewer_accuracy_is_compared_with_risk_agent(self) -> None:
        document = {
            "doc_id": "demo",
            "file_name": "demo.pdf",
            "cases": [
                {
                    "case_id": "demo_001",
                    "clause_anchor": "甲方免除全部责任",
                    "point_keywords": ["免责"],
                    "expected_status": "RISK_FOUND",
                }
            ],
        }
        report = {
            "results": [
                {
                    "result_id": "result_1",
                    "clause": {"raw_content": "甲方免除全部责任。"},
                    "review_point": {"point": "全部免责"},
                    "risk_result": {"status": "NO_RISK"},
                    "final_status": "RISK_FOUND",
                }
            ]
        }
        evaluated = evaluate_report(document, report)
        metrics = evaluated["metrics"]
        self.assertEqual(0.0, metrics["risk_agent_status_accuracy"])
        self.assertEqual(1.0, metrics["final_status_accuracy"])
        self.assertEqual(1.0, metrics["reviewer_accuracy_delta"])
        self.assertEqual(1, metrics["reviewer_improved_count"])


class ChineseSectionFallbackTest(unittest.TestCase):
    def test_chinese_numbered_sections_are_promoted_when_no_headings_exist(self) -> None:
        texts = [
            "委托合同",
            "一、委托事项",
            "受托人负责完成绩效评价。",
            "二、合同价款",
            "合同价款为人民币一万元。",
        ]
        regions = [
            ContentRegion(
                region_id=index,
                type="paragraph",
                text=text,
                page_num=1,
                bbox=(10, 10 + index * 20, 500, 25 + index * 20),
                font_size=10.0,
            )
            for index, text in enumerate(texts)
        ]

        clauses = ContractDispatcher().dispatch(regions, doc_name="委托合同")
        article_numbers = {clause.article_no for clause in clauses}
        self.assertIn("一", article_numbers)
        self.assertIn("二", article_numbers)
        self.assertTrue(any("绩效评价" in clause.raw_content for clause in clauses))
        self.assertTrue(any("合同价款" in clause.raw_content for clause in clauses))


if __name__ == "__main__":
    unittest.main()
