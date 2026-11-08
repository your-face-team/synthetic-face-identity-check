"""가짜 외형 계산기로 오류 뒤 결과 보존을 검사한다. 사진·모델은 불러오지 않는다."""

from contextlib import ExitStack, redirect_stdout
import importlib.metadata
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import src
from tools import score_demo_appearance as scoring


class VersionCollectionTests(unittest.TestCase):
    def test_headless_version_records_canonical_and_actual_distribution(self):
        def version(name):
            if name == "opencv-python":
                raise importlib.metadata.PackageNotFoundError(name)
            return "headless-version" if name == "opencv-python-headless" else "test-version"

        with patch.object(scoring.importlib.metadata, "version", side_effect=version):
            result = scoring.collect_versions()
        self.assertEqual(result["opencv-python"], "headless-version")
        self.assertEqual(result["opencv-python-headless"], "headless-version")
        self.assertEqual(result["numpy"], "test-version")

    def test_all_missing_metadata_is_recorded_as_null(self):
        with patch.object(scoring.importlib.metadata, "version",
                          side_effect=importlib.metadata.PackageNotFoundError("test")):
            result = scoring.collect_versions()
        self.assertEqual(result, dict.fromkeys(scoring.VERSION_PACKAGES))

    def test_unexpected_metadata_error_is_not_hidden(self):
        with patch.object(scoring.importlib.metadata, "version", side_effect=OSError("metadata unavailable")):
            with self.assertRaisesRegex(OSError, "metadata unavailable"):
                scoring.collect_versions()


class ScoringErrorTests(unittest.TestCase):
    def setUp(self):
        # 테스트의 모든 파일도 저장소 results 아래 임시 폴더 안에서만 만든다.
        temporary = tempfile.TemporaryDirectory(dir=scoring.REPO / "results")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        checkpoint = self.root / ".venv/torch_home/hub/checkpoints/alexnet-owt-7be5be79.pth"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"unused fake checkpoint")
        self.folder = self.root / "results/input"
        self.folder.mkdir(parents=True)
        self.pairs_path = self.folder / "pairs.json"
        self.document = {"input_size": [112, 112], "purpose": "synthetic unit test",
                         "preprocessing": "fake RGB array"}
        self.pairs = [{"pair_id": f"p{i}", "group": "TEST", "condition": "기준",
                       "baseline_image": f"left{i}.png", "comparison_image": f"right{i}.png"}
                      for i in range(3)]

        # 실제 torch·LPIPS 초기화를 막고 숫자만 반환하는 가짜 계산기를 사용한다.
        self.fake_torch = types.ModuleType("torch")
        self.fake_torch.manual_seed = Mock()
        self.fake_torch.set_num_threads = Mock()
        self.fake_metrics = types.ModuleType("src.metrics")
        self.fake_metrics.load_rgb = Mock(return_value=np.zeros((112, 112, 3), dtype=np.uint8))
        self.fake_metrics.ssim = Mock(return_value=.25)
        self.fake_scorer = Mock(return_value=(np.array([.8]), {}))
        self.fake_metrics.LpipsSim = Mock(return_value=self.fake_scorer)

        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(scoring, "REPO", self.root))
        self.stack.enter_context(patch.dict(sys.modules, {"torch": self.fake_torch,
                                                       "src.metrics": self.fake_metrics}))
        self.stack.enter_context(patch.object(src, "metrics", self.fake_metrics, create=True))
        self.stack.enter_context(patch.dict(os.environ))
        self.stack.enter_context(patch.object(sys, "path", list(sys.path)))
        self.stack.enter_context(patch.object(scoring.importlib.metadata, "version", return_value="test-version"))

    def calculate(self):
        with redirect_stdout(io.StringIO()):
            return scoring.calculate(self.pairs_path, self.document, self.pairs)

    def stored_report(self):
        reports = list(self.folder.glob("외형점수_*/scores.json"))
        self.assertEqual(len(reports), 1)
        return json.loads(reports[0].read_text()), reports[0].parent

    def test_opencv_read_error_preserves_successes_before_and_after_failure(self):
        def read_image(path):
            if path.name == "left1.png":
                raise cv2.error("synthetic image read failure")
            return np.zeros((112, 112, 3), dtype=np.uint8)

        self.fake_metrics.load_rgb.side_effect = read_image
        with self.assertRaisesRegex(RuntimeError, "계산 실패한 쌍"):
            self.calculate()
        report, output = self.stored_report()
        self.assertEqual(report["success_count"], 2)
        self.assertEqual([r["status"] for r in report["rows"]], ["ok", "error", "ok"])
        failed = report["rows"][1]
        for name in ("ssim", "lpips", "lpips_similarity"):
            self.assertIsNone(failed[name])
        self.assertIn("synthetic image read failure", failed["error"])
        self.assertIn("p1 | 계산 실패", (output / "결과보기.txt").read_text())
        self.assertEqual(self.fake_scorer.call_count, 2)

    def test_headless_metadata_is_collected_before_calculation_and_saved(self):
        events = []

        def version(name):
            events.append("version")
            if name == "opencv-python":
                raise importlib.metadata.PackageNotFoundError(name)
            return "headless-version" if name == "opencv-python-headless" else "test-version"

        def read_image(path):
            events.append("read")
            return np.zeros((112, 112, 3), dtype=np.uint8)

        self.fake_metrics.load_rgb.side_effect = read_image
        with patch.object(scoring.importlib.metadata, "version", side_effect=version):
            self.calculate()
        report, _ = self.stored_report()
        self.assertLess(max(i for i, value in enumerate(events) if value == "version"),
                        min(i for i, value in enumerate(events) if value == "read"))
        self.assertEqual(report["versions"]["opencv-python-headless"], "headless-version")
        self.assertEqual(report["versions"]["opencv-python"], "headless-version")
        self.assertEqual(report["opencv_distribution"], "opencv-python-headless")
        self.assertEqual(report["success_count"], 3)

    def test_missing_package_metadata_does_not_discard_calculated_results(self):
        with patch.object(scoring.importlib.metadata, "version",
                          side_effect=importlib.metadata.PackageNotFoundError("test")):
            self.calculate()
        report, _ = self.stored_report()
        self.assertEqual(report["versions"], dict.fromkeys(scoring.VERSION_PACKAGES))
        self.assertIsNone(report["opencv_distribution"])
        self.assertEqual(report["success_count"], 3)

    def test_model_initialization_error_still_stops_before_any_pair(self):
        self.fake_metrics.LpipsSim.side_effect = RuntimeError("model initialization failed")
        with self.assertRaisesRegex(RuntimeError, "model initialization failed"):
            self.calculate()
        self.fake_metrics.load_rgb.assert_not_called()
        self.assertEqual(list(self.folder.glob("외형점수_*")), [])


if __name__ == "__main__":
    unittest.main()
