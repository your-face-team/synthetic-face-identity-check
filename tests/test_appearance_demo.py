"""이미 계산한 숫자만으로 결과 읽기·미계산 구분·안전한 보고서를 확인한다."""

import copy
from itertools import combinations
import json
import math
import unittest

from src import appearance_demo as demo


def pair(index=1, *, status="ok", ssim=0.0, lpips_similarity=-0.2):
    return {"pair_id": f"p{index}", "pair_type": "cross_group_same_condition",
            "left_group": "A", "right_group": "B", "left_condition": "기준", "right_condition": "기준",
            "left_image": f"112/A_{index}.png", "right_image": f"112/B_{index}.png", "status": status,
            "ssim": ssim, "lpips_similarity": lpips_similarity}


def angle_rows():
    """실제 결과와 무관한 세 그룹의 완전 조합을 만든다."""
    rows = []
    for index, group in enumerate(("A", "B", "C"), start=1):
        row = pair(f"within_{group}", ssim=.8 - index * .1, lpips_similarity=index * .1)
        row.update(pair_type="within_group_condition_change", left_group=group, right_group=group,
                   left_condition="기준", right_condition="각도",
                   left_image=f"112/{group}_기준.png", right_image=f"112/{group}_각도.png")
        rows.append(row)
    for index, (left, right) in enumerate(combinations(("A", "B", "C"), 2)):
        row = pair(f"cross_{left}_{right}", ssim=.2 + index * .1, lpips_similarity=.6 + index * .1)
        row.update(left_group=left, right_group=right, left_image=f"112/{left}_기준.png",
                   right_image=f"112/{right}_기준.png")
        rows.append(row)
    return rows


class AngleBaselineComparisonTests(unittest.TestCase):
    def comparison(self, rows):
        return demo.angle_baseline_comparison(demo.parse_results({"rows": rows}).rows)

    def test_complete_condition_sets_are_not_selected_representative_pairs(self):
        rows = angle_rows()
        original = copy.deepcopy(rows)
        result = self.comparison(rows)
        self.assertEqual(rows, original)
        self.assertEqual(result["groups"], ["A", "B", "C"])
        self.assertEqual(result["selected_count"], 6)
        self.assertEqual(result["expected_within_count"], 3)
        self.assertEqual(result["expected_cross_count"], 3)
        self.assertTrue(result["complete"])
        self.assertTrue(result["all_selected_ok"])
        self.assertTrue(result["comparable"])
        self.assertTrue(result["all_lower"])
        self.assertEqual(result["order_comparison_count"], 9)
        self.assertEqual(result["evaluated_comparison_count"], 9)
        self.assertEqual(result["lower_comparison_count"], 9)
        self.assertAlmostEqual(result["margin"], .3)
        self.assertEqual(result["issues"], [])
        summary = result["within_summary"]
        self.assertEqual((summary["total"], summary["ok"], summary["error"]), (3, 3, 0))
        self.assertAlmostEqual(summary["lpips_similarity"]["min"], .1)
        self.assertAlmostEqual(summary["lpips_similarity"]["median"], .2)
        self.assertAlmostEqual(summary["lpips_similarity"]["max"], .3)

    def test_reversed_rows_and_normalized_baseline_paths_are_supported(self):
        rows = angle_rows()
        for row in (rows[1], rows[3]):
            for suffix in ("group", "condition", "image"):
                row[f"left_{suffix}"], row[f"right_{suffix}"] = row[f"right_{suffix}"], row[f"left_{suffix}"]
        rows[0]["left_image"] = "112\\A_기준.png"
        result = self.comparison(rows)
        self.assertTrue(result["all_lower"])
        self.assertEqual(result["baseline_files"]["A"], "112/A_기준.png")

    def test_equal_or_overlapping_lpips_scores_are_not_all_lower(self):
        for within_value in (.6, .65):
            with self.subTest(within_value=within_value):
                rows = angle_rows()
                rows[0]["lpips_similarity"] = within_value
                result = self.comparison(rows)
                self.assertTrue(result["comparable"])
                self.assertFalse(result["all_lower"])
                self.assertEqual(result["lower_comparison_count"], 8)
                self.assertLessEqual(result["margin"], 0)

    def test_missing_angle_or_cross_group_combination_blocks_full_order_claim(self):
        for index in (0, 3):
            with self.subTest(missing_index=index):
                rows = angle_rows()
                rows.pop(index)
                result = self.comparison(rows)
                self.assertFalse(result["complete"])
                self.assertFalse(result["comparable"])
                self.assertIsNone(result["all_lower"])
                self.assertIsNone(result["lower_comparison_count"])
                self.assertIsNone(result["margin"])
                self.assertEqual(result["evaluated_comparison_count"], 0)
                self.assertTrue(result["issues"])

    def test_duplicate_angle_and_cross_combinations_are_not_complete(self):
        for index in (0, 3):
            with self.subTest(duplicate_index=index):
                rows = angle_rows()
                duplicate = copy.deepcopy(rows[index])
                duplicate["pair_id"] += "_duplicate"
                rows.append(duplicate)
                # 파일 쌍 중복은 parser도 거부한다. helper의 조합 검사도 별도로 확인한다.
                result = demo.angle_baseline_comparison(rows)
                self.assertFalse(result["complete"])
                self.assertIsNone(result["all_lower"])

    def test_pending_or_failed_selected_row_preserves_partial_summary_without_claim(self):
        for status in ("not_calculated", "error"):
            for index, selected in ((0, "within"), (3, "cross")):
                with self.subTest(status=status, selected=selected):
                    rows = angle_rows()
                    rows[index].update(status=status, ssim=None, lpips_similarity=None)
                    result = self.comparison(rows)
                    self.assertTrue(result["complete"])
                    self.assertFalse(result["all_selected_ok"])
                    self.assertFalse(result["comparable"])
                    self.assertIsNone(result["all_lower"])
                    self.assertEqual(result[f"{selected}_summary"]["ok"], 2)
                    self.assertEqual(result[f"{selected}_summary"][status], 1)

    def test_unselected_failure_does_not_invalidate_selected_condition_scores(self):
        rows = angle_rows()
        other = copy.deepcopy(rows[0])
        other.update(pair_id="other", right_condition="표정", right_image="112/A_표정.png",
                     status="error", ssim=None, lpips_similarity=None)
        result = self.comparison(rows + [other])
        self.assertEqual(result["selected_count"], 6)
        self.assertTrue(result["all_lower"])

    def test_group_with_no_baseline_is_not_silently_ignored(self):
        rows = angle_rows()
        other = copy.deepcopy(rows[0])
        other.update(pair_id="extra_group", left_group="D", right_group="D", left_condition="표정",
                     left_image="112/D_표정.png", right_image="112/D_각도.png")
        result = self.comparison(rows + [other])
        self.assertEqual(result["groups"], ["A", "B", "C", "D"])
        self.assertIsNone(result["baseline_files"]["D"])
        self.assertFalse(result["complete"])
        self.assertIsNone(result["all_lower"])
        self.assertTrue(any("D: 기준 파일이 없습니다" in issue for issue in result["issues"]))

    def test_inconsistent_baseline_file_blocks_claim_even_with_complete_group_pairs(self):
        rows = angle_rows()
        rows[0]["left_image"] = "112/A_다른기준.png"
        result = self.comparison(rows)
        self.assertEqual(result["selected_count"], 6)
        self.assertIsNone(result["baseline_files"]["A"])
        self.assertFalse(result["complete"])
        self.assertIsNone(result["all_lower"])
        self.assertTrue(any("일관되지" in issue for issue in result["issues"]))

    def test_shared_baseline_filename_across_group_labels_blocks_claim(self):
        rows = angle_rows()
        for row in rows:
            for side in ("left", "right"):
                if row[f"{side}_image"] == "112/B_기준.png":
                    row[f"{side}_image"] = "112/A_기준.png"
        result = demo.angle_baseline_comparison(rows)
        self.assertFalse(result["complete"])
        self.assertIsNone(result["all_lower"])
        self.assertTrue(any("서로 다른 그룹 라벨" in issue for issue in result["issues"]))

    def test_shared_angle_file_across_groups_blocks_claim_after_path_normalization(self):
        rows = angle_rows()
        rows[0]["right_image"] = "112/shared_angle.png"
        rows[1]["right_image"] = "112\\nested\\..\\shared_angle.png"
        result = self.comparison(rows)
        self.assertFalse(result["complete"])
        self.assertFalse(result["comparable"])
        self.assertIsNone(result["all_lower"])
        self.assertEqual(result["evaluated_comparison_count"], 0)
        self.assertTrue(any("동일한 이미지 파일" in issue for issue in result["issues"]))

    def test_another_groups_baseline_reused_as_angle_file_blocks_claim(self):
        rows = angle_rows()
        # 이 입력은 parser의 중복 파일 쌍 검사도 막지만 helper에서도 소유권을 확인한다.
        rows[1]["right_image"] = "112/./A_기준.png"
        result = demo.angle_baseline_comparison(rows)
        self.assertFalse(result["complete"])
        self.assertIsNone(result["all_lower"])
        self.assertTrue(any("동일한 이미지 파일" in issue for issue in result["issues"]))

    def test_file_ownership_collision_in_unselected_condition_also_blocks_claim(self):
        rows = angle_rows()
        other = copy.deepcopy(rows[2])
        other.update(pair_id="conflicting_expression", right_condition="표정",
                     right_image="112/A_각도.png")
        result = self.comparison(rows + [other])
        self.assertEqual(result["selected_count"], 6)
        self.assertFalse(result["complete"])
        self.assertIsNone(result["all_lower"])
        self.assertTrue(any("동일한 이미지 파일" in issue for issue in result["issues"]))

    def test_empty_input_has_no_vacuous_true_or_crashing_html(self):
        result = demo.angle_baseline_comparison([])
        self.assertFalse(result["complete"])
        self.assertFalse(result["comparable"])
        self.assertIsNone(result["all_lower"])
        self.assertIsNone(result["within_summary"]["lpips_similarity"]["median"])
        report = demo.build_html_report(demo.AppearanceResults((), {}, "rows"))
        self.assertIn("판단을 보류합니다", report)

    def test_html_reports_all_condition_rows_and_explains_scope(self):
        result = demo.parse_results({"rows": angle_rows()})
        report = demo.build_html_report(result)
        self.assertIn("기준↔각도 조건과 기준↔기준 조건의 전체 비교", report)
        self.assertIn("모든 순서 대조에서 엄격히 낮습니다", report)
        self.assertIn("9/9회", report)
        self.assertIn("독립 표본 수가 아닙니다", report)
        self.assertIn("사후 탐색", report)
        self.assertIn("SSIM의 전부 분리 결과로 해석하지 않습니다", report)
        for row in result.rows:
            self.assertIn(row["pair_id"], report)

    def test_incomplete_html_does_not_claim_all_lower(self):
        rows = angle_rows()
        rows[0].update(status="error", ssim=None, lpips_similarity=None)
        report = demo.build_html_report(demo.parse_results({"rows": rows}))
        self.assertIn("판단을 보류합니다", report)
        self.assertNotIn("모든 순서 대조에서 엄격히 낮습니다", report)


class AppearanceDemoTests(unittest.TestCase):
    def test_descriptive_policy_and_opencv_source_survive_export(self):
        policy = {
            "scope": "fixed_case_appearance_demo",
            "pair_observations_independent": False,
            "confidence_intervals_computed": False,
            "confidence_interval_reason": "사진 반복 사용으로 쌍 단위 CI를 산출하지 않음.",
        }
        result = demo.parse_results({"pairs": [pair()], "descriptive_statistics_policy": policy,
                                     "opencv_distribution": "opencv-python-headless"})
        exported = demo.parse_results(demo.export_json(result))
        self.assertEqual(exported.metadata["descriptive_statistics_policy"], policy)
        self.assertEqual(exported.metadata["opencv_distribution"], "opencv-python-headless")
        self.assertIn("신뢰구간은 산출하지 않습니다", demo.build_html_report(exported))

    def test_prior_colab_format_preserves_real_zero_and_negative_similarity(self):
        row = {"pair_id": "A_각도", "group": "A", "condition": "각도", "baseline_image": "112/A_기준.png",
               "comparison_image": "112/A_각도.png", "status": "ok", "ssim": 0,
               "lpips_similarity": -0.15}
        result = demo.parse_results(json.dumps({"runtime": "Colab", "rows": [row]}).encode())
        self.assertEqual(result.rows[0]["left_condition"], "기준")
        self.assertEqual(result.rows[0]["ssim"], 0.0)
        self.assertEqual(result.rows[0]["lpips_similarity"], -0.15)
        self.assertEqual(result.metadata["runtime"], "Colab")
        self.assertEqual(demo.result_counts(result.rows)["ok"], 1)

    def test_49_manifest_keeps_31_pending_and_ignores_stale_header_counts(self):
        rows = [pair(index) for index in range(18)]
        rows += [pair(index, status="not_calculated", ssim=None, lpips_similarity=None) for index in range(18, 49)]
        result = demo.parse_results({"pairs": rows, "success_count": 49})
        self.assertEqual(demo.result_counts(result.rows), {"total": 49, "ok": 18, "not_calculated": 31, "error": 0})
        summary = demo.summarize_rows(result.rows)[0]
        self.assertEqual(summary["n"], 18)
        self.assertEqual(summary["ssim_median"], 0.0)
        self.assertIsNone(result.rows[-1]["ssim"])
        exported = json.loads(demo.export_json(result))
        self.assertIsNone(exported["rows"][-1]["ssim"])
        self.assertEqual(demo.parse_results(exported).rows, result.rows)

    def test_missing_required_filename_and_score_are_rejected(self):
        for key in ("left_image", "right_image", "ssim", "lpips_similarity", "left_group", "right_condition"):
            with self.subTest(key=key):
                row = pair()
                row.pop(key)
                with self.assertRaises(demo.AppearanceDataError):
                    demo.parse_results({"pairs": [row]})

    def test_nonfinite_bool_and_string_scores_are_rejected(self):
        for value in (math.nan, math.inf, -math.inf, True, "0.4", None, 10**1000):
            with self.subTest(value=str(value)[:30]):
                row = pair()
                row["ssim"] = value
                with self.assertRaises(demo.AppearanceDataError):
                    demo.parse_results({"pairs": [row]})

    def test_pending_and_failed_scores_cannot_be_filled_with_zero(self):
        for status in ("not_calculated", "error"):
            with self.subTest(status=status):
                with self.assertRaises(demo.AppearanceDataError):
                    demo.parse_results({"pairs": [pair(status=status, ssim=0, lpips_similarity=None)]})
                valid = demo.parse_results({"pairs": [pair(status=status, ssim=None, lpips_similarity=None)]})
                self.assertEqual(demo.result_counts(valid.rows)[status], 1)
                self.assertIsNone(demo.summarize_rows(valid.rows)[0]["ssim_median"])

    def test_duplicate_ids_and_reversed_file_pairs_are_rejected(self):
        first, second = pair(1), pair(2)
        second["pair_id"] = first["pair_id"]
        with self.assertRaises(demo.AppearanceDataError):
            demo.parse_results({"pairs": [first, second]})
        second = pair(2)
        second["left_image"], second["right_image"] = first["right_image"], first["left_image"]
        with self.assertRaises(demo.AppearanceDataError):
            demo.parse_results({"pairs": [first, second]})

    def test_duplicate_json_keys_and_invalid_status_are_rejected(self):
        with self.assertRaises(demo.AppearanceDataError):
            demo.parse_results('{"pairs":[],"pairs":[]}')
        for status in ("passed", [], {}):
            with self.subTest(status=status):
                row = pair()
                row["status"] = status
                with self.assertRaises(demo.AppearanceDataError):
                    demo.parse_results({"pairs": [row]})

    def test_filter_and_summary_keep_conditions_and_metrics_separate(self):
        first, second = pair(1, ssim=-0.2, lpips_similarity=0.8), pair(2, ssim=0.4, lpips_similarity=0.6)
        second["left_condition"] = second["right_condition"] = "각도"
        third = pair(3, status="not_calculated", ssim=None, lpips_similarity=None)
        rows = demo.parse_results({"pairs": [first, second, third]}).rows
        selected = demo.filter_rows(rows, conditions=["각도"])
        self.assertEqual([row["pair_id"] for row in selected], ["p2"])
        summary = demo.summarize_rows(rows)[0]
        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["n"], 2)
        self.assertAlmostEqual(summary["ssim_median"], 0.1)
        self.assertAlmostEqual(summary["lpips_similarity_median"], 0.7)

    def test_report_escapes_untrusted_text_and_never_exports_images_or_identity(self):
        row = pair()
        row["left_image"] = '<script>alert("name")</script>.png'
        row["confounders_note"] = '<img src=x onerror="alert(1)">'
        row["identity"] = 0.99
        row["image_base64"] = "private-image-pixels"
        result = demo.parse_results({"pairs": [row], "runtime": "</pre><script>alert(1)</script>"})
        report = demo.build_html_report(result)
        self.assertNotIn("<script>", report)
        self.assertNotIn("<img", report)
        self.assertIn("&lt;script&gt;", report)
        self.assertIn("&lt;img", report)
        exported = demo.export_json(result)
        self.assertNotIn('"identity"', exported)
        self.assertNotIn("private-image-pixels", exported)
        self.assertIn("-0.2000", report)
        self.assertIn("동일인 여부나 개인정보 안전성을 판정하지 않습니다", report)

    def test_parser_does_not_mutate_source(self):
        payload = {"pairs": [pair()], "runtime": "Colab"}
        original = copy.deepcopy(payload)
        demo.parse_results(payload)
        self.assertEqual(payload, original)

    def test_aligned_input_metadata_survives_export_and_report(self):
        metadata = {
            "input_variant": "face_aligned_112", "alignment_method": "5-point similarity transform",
            "detector": {"name": "YuNet", "source": "https://example.test/detector", "sha256": "abc"},
            "alignment_summary": {"total": 22, "ok": 21, "error": 1, "retried": 2},
            "aligned_images_saved": False,
        }
        result = demo.parse_results({"pairs": [pair()], **metadata})
        self.assertEqual({key: result.metadata[key] for key in metadata}, metadata)
        self.assertEqual(demo.input_variant_label(result.metadata), "얼굴 5점 정렬 크롭 ·112×112")
        self.assertEqual(demo.parse_results(demo.export_json(result)).metadata, result.metadata)
        self.assertIn("입력 버전: 얼굴 5점 정렬 크롭 ·112×112", demo.build_html_report(result))

    def test_legacy_center_crop_label_requires_explicit_no_alignment(self):
        preprocessing = "EXIF 방향 보정 → 중앙 정사각 크롭 → Lanczos 112×112 RGB PNG"
        self.assertEqual(demo.input_variant_label({"preprocessing": preprocessing}), "입력 버전 미기재")
        self.assertEqual(demo.input_variant_label({"preprocessing": preprocessing,
                                                  "automatic_face_alignment_performed": False}),
                         "중앙 정사각 크롭 ·112×112")
        self.assertEqual(demo.input_variant_label({"input_variant": "center_square_112"}),
                         "중앙 정사각 크롭 ·112×112")
        self.assertEqual(demo.input_variant_label({"preprocessing": preprocessing,
                                                  "automatic_face_alignment_performed": 0}), "입력 버전 미기재")

    def test_alignment_counts_reject_invalid_or_contradictory_photo_counts(self):
        for summary in ({"total": 22, "ok": 22, "error": 1, "retried": 0},
                        {"total": 22, "ok": 21, "error": 1, "retried": 23},
                        {"total": 22, "ok": True, "error": 21, "retried": 0}):
            with self.subTest(summary=summary):
                with self.assertRaises(demo.AppearanceDataError):
                    demo.parse_results({"pairs": [pair()], "alignment_summary": summary})

    def test_multiline_error_is_display_text_while_paths_stay_strict(self):
        row = {"pair_id": "A_각도", "group": "A", "condition": "각도", "baseline_image": "112/A_기준.png",
               "comparison_image": "112/A_각도.png", "status": "error", "ssim": None,
               "lpips_similarity": None, "error": "OpenCV error:\n  resize failed\r\n\t(details)\x00"}
        result = demo.parse_results({"rows": [row]})
        self.assertEqual(result.rows[0]["error"], "OpenCV error: resize failed (details)")
        self.assertEqual(demo.result_counts(result.rows)["error"], 1)
        for text, expected in (("", None), (" \n\t", None), ("x" * 5000, "x" * 4096)):
            with self.subTest(length=len(text)):
                row["error"] = text
                self.assertEqual(demo.parse_results({"rows": [row]}).rows[0]["error"], expected)
        row["baseline_image"] = "112/A_기준.png\ninvalid"
        with self.assertRaises(demo.AppearanceDataError):
            demo.parse_results({"rows": [row]})


if __name__ == "__main__":
    unittest.main()
