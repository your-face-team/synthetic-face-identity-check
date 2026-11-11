"""가짜 제공 수치만으로 표시·집계 검증을 확인한다. 사진·모델은 사용하지 않는다."""

import copy
import json
import math
import unittest

from src import provided_demo_report as provided


def payload():
    return {
        "report_type": "provided_team_demo_v1",
        "provenance": {
            "author": "가상 담당자", "source_url": "https://example.invalid/source",
            "pr_url": "https://example.invalid/pr", "source_commit": "fake-commit",
            "reported_run_id": "fake-run", "reported_at": "가상 기록일", "model": "가상 모델",
            "preprocessing": "제공자가 기재한 전처리", "runtime": "가상 환경",
            "raw_files_received": False, "precision_note": "표시된 자리수만 제공받음",
        },
        "reported_totals": {"participants": 2, "images": 5, "pairs": 5, "successful_pairs": 5, "failed_pairs": 0},
        "reported_thresholds": {"identity": .4, "ssim": .5, "lpips_similarity": .6,
                                "source_note": "담당자가 제공한 기준값; 표시만 수행"},
        "summary_rows": [
            {"label": "같은 그룹", "pairs": 3, "reported_identity_above": 3, "reported_warning": 1,
             "reported_appearance_exceed": 2, "reported_below_both": 0},
            {"label": "다른 그룹", "pairs": 2, "reported_identity_above": 1, "reported_warning": 1,
             "reported_appearance_exceed": 0, "reported_below_both": 1},
        ],
        "condition_rows": [{"condition": "가상 조건", "pairs": 2, "reported_candidates": 1,
                            "identity_min": .2, "identity_max": .7}],
        "within_rows": [{"group": "사용자 A", "condition": "가상 조건", "identity": .1,
                         "ssim": .2, "lpips_similarity": .3, "reported_result": "담당자 원문 판정"}],
        "cross_rows": [{"pair": "사용자 A-사용자 B", "identity": .8, "ssim": .1,
                        "lpips_similarity": .4, "reported_result": "담당자 원문 경고"}],
        "review_notes": ["다른 그룹 경고는 별도 확인 대상이며 같은 그룹 후보에 합산하지 않음"],
    }


class ProvidedDemoReportTests(unittest.TestCase):
    def test_partial_details_do_not_need_to_equal_reported_total(self):
        report = provided.parse_report(payload())
        self.assertEqual(report.data["reported_totals"]["pairs"], 5)
        self.assertEqual(len(report.data["within_rows"]), 1)
        self.assertEqual(len(report.data["cross_rows"]), 1)
        self.assertEqual(provided.summary_table(report)[1]["제공 경고"], 1)
        self.assertEqual(provided.detail_table(report)[0]["제공 판정(원문)"], "담당자 원문 판정")
        self.assertEqual(provided.condition_table(report)[0]["제공 후보 수"], 1)

    def test_export_preserves_source_labels_values_and_does_not_mutate_payload(self):
        source = payload()
        original = copy.deepcopy(source)
        report = provided.parse_report(source)
        self.assertEqual(source, original)
        self.assertEqual(json.loads(provided.export_json(report)), original)
        self.assertEqual(provided.parse_report(provided.export_json(report)).data, original)
        source["within_rows"][0]["identity"] = .9
        self.assertEqual(report.data["within_rows"][0]["identity"], .1)

    def test_thresholds_never_change_provided_decisions(self):
        first = payload()
        second = payload()
        second["reported_thresholds"].update(identity=-.7, ssim=-.8, lpips_similarity=-.9)
        first_report, second_report = provided.parse_report(first), provided.parse_report(second)
        self.assertEqual(provided.detail_table(first_report), provided.detail_table(second_report))
        self.assertEqual(provided.summary_table(first_report), provided.summary_table(second_report))

    def test_missing_metrics_stay_none_and_optional_cross_decision_stays_unprovided(self):
        source = payload()
        source["within_rows"][0].update(identity=None, ssim=None, lpips_similarity=None)
        source["condition_rows"][0].update(identity_min=None, identity_max=None)
        source["cross_rows"][0].pop("reported_result")
        report = provided.parse_report(source)
        self.assertIsNone(provided.detail_table(report)[0]["제공 신원 점수"])
        self.assertIsNone(provided.condition_table(report)[0]["제공 신원 점수 최솟값"])
        self.assertIsNone(provided.detail_table(report, "cross")[0]["제공 판정(원문)"])
        self.assertIsNone(json.loads(provided.export_json(report))["within_rows"][0]["ssim"])
        self.assertIn("미제공", provided.build_html_report(report))

    def test_missing_or_null_required_counts_are_errors(self):
        for kind in ("missing", "null"):
            with self.subTest(kind=kind):
                source = payload()
                if kind == "missing":
                    source["summary_rows"][0].pop("reported_warning")
                else:
                    source["summary_rows"][0]["reported_warning"] = None
                with self.assertRaises(provided.ProvidedReportError):
                    provided.parse_report(source)

    def test_count_sums_and_bounds_are_checked_without_reclassifying(self):
        for kind in ("success_total", "three_categories", "summary_total", "identity_count", "condition_count", "too_many_details"):
            with self.subTest(kind=kind):
                source = payload()
                if kind == "success_total":
                    source["reported_totals"]["failed_pairs"] = 1
                elif kind == "three_categories":
                    source["summary_rows"][0]["reported_below_both"] = 1
                elif kind == "summary_total":
                    source["reported_totals"].update(pairs=6, successful_pairs=6)
                elif kind == "identity_count":
                    source["summary_rows"][0]["reported_identity_above"] = 4
                elif kind == "condition_count":
                    source["condition_rows"][0]["reported_candidates"] = 3
                else:
                    source["cross_rows"] += [dict(source["cross_rows"][0], pair=f"extra-{i}") for i in range(4)]
                with self.assertRaises(provided.ProvidedReportError):
                    provided.parse_report(source)

    def test_nonfinite_bool_or_string_numbers_and_invalid_counts_are_rejected(self):
        for value in (math.nan, math.inf, -math.inf, True, "0.5", 10 ** 1000):
            for target in ("threshold", "detail"):
                with self.subTest(value=str(value)[:20], target=target):
                    source = payload()
                    if target == "threshold":
                        source["reported_thresholds"]["identity"] = value
                    else:
                        source["cross_rows"][0]["identity"] = value
                    with self.assertRaises(provided.ProvidedReportError):
                        provided.parse_report(source)
        for value in (-1, True, 1.5, "5", None):
            source = payload()
            source["reported_totals"]["images"] = value
            with self.subTest(count=value), self.assertRaises(provided.ProvidedReportError):
                provided.parse_report(source)

    def test_duplicate_summary_condition_and_detail_rows_are_rejected(self):
        for name in ("summary_rows", "condition_rows", "within_rows", "cross_rows"):
            source = payload()
            source[name].append(copy.deepcopy(source[name][0]))
            with self.subTest(rows=name), self.assertRaises(provided.ProvidedReportError):
                provided.parse_report(source)

    def test_invalid_range_and_unknown_payload_fields_are_rejected(self):
        source = payload()
        source["condition_rows"][0].update(identity_min=.8, identity_max=.2)
        with self.assertRaises(provided.ProvidedReportError):
            provided.parse_report(source)
        source = payload()
        source["within_rows"][0]["embedding"] = [1, 2]
        with self.assertRaises(provided.ProvidedReportError):
            provided.parse_report(source)
        with self.assertRaises(ValueError):
            provided.detail_table(provided.parse_report(payload()), "unknown")

    def test_bytes_json_errors_duplicate_keys_and_schema_are_checked(self):
        report = provided.parse_report(b"\xef\xbb\xbf" + json.dumps(payload()).encode())
        self.assertEqual(report.data, payload())
        for invalid in (b"\xff", "[]", "{}", '{"x": 1, "x": 2}'):
            with self.subTest(invalid=invalid), self.assertRaises(provided.ProvidedReportError):
                provided.parse_report(invalid)
        source = payload()
        source["report_type"] = "unknown"
        with self.assertRaises(provided.ProvidedReportError):
            provided.parse_report(source)

    def test_html_escapes_source_and_decisions_and_keeps_cohort_warning_separate(self):
        source = payload()
        source["provenance"]["author"] = "<script>alert(1)</script>"
        source["within_rows"][0]["reported_result"] = '<img src=x onerror="alert(2)">'
        report = provided.parse_report(source)
        html = provided.build_html_report(report)
        self.assertIn("지오 제공 결과 정리", html)
        self.assertIn("원본 결과 파일을 수신하지 않았습니다", html)
        self.assertIn("제공 전체 요약 5쌍", html)
        self.assertIn("같은 그룹 1행, 다른 그룹 1행", html)
        self.assertIn("정답 라벨과 충돌하는 기준 초과(확인 대상)", html)
        self.assertIn("같은 그룹의 사각지대 후보와 합산하지 않습니다", html)
        self.assertIn("전체 그래프를 만들 수 없습니다", html)
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("&lt;img", html)
        self.assertNotIn("24/24", html)
        self.assertNotIn("YuNet", html)
        self.assertEqual(provided.summary_table(report)[0]["제공 경고"], 1)
        self.assertEqual(provided.summary_table(report)[1]["제공 경고"], 1)


if __name__ == "__main__":
    unittest.main()
