"""이미 계산한 숫자만으로 결과 읽기·미계산 구분·안전한 보고서를 확인한다."""

import copy
import json
import math
import unittest

from src import appearance_demo as demo


def pair(index=1, *, status="ok", ssim=0.0, lpips_similarity=-0.2):
    return {"pair_id": f"p{index}", "pair_type": "cross_group_same_condition",
            "left_group": "A", "right_group": "B", "left_condition": "기준", "right_condition": "기준",
            "left_image": f"112/A_{index}.png", "right_image": f"112/B_{index}.png", "status": status,
            "ssim": ssim, "lpips_similarity": lpips_similarity}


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
