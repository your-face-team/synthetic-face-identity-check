"""사진 없이 합성 점수만 사용해 전체 비교 그래프의 누락·잘못된 조건명을 검사한다."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from matplotlib.figure import Figure

from src import appearance_demo as demo
from tools.package_appearance_comparison import make_comparison_plot


def synthetic_rows():
    """두 그룹과 세 쌍의 파일명·외형 점수만 만든다."""
    rows = []
    for group, value in (("A", -.25), ("B", .2)):
        rows.append({"pair_id": f"within_{group}", "pair_type": "within_group_condition_change",
                     "left_group": group, "right_group": group, "left_condition": "기준", "right_condition": "각도",
                     "left_image": f"{group}_base.png", "right_image": f"{group}_angle.png", "status": "ok",
                     "ssim": .1, "lpips_similarity": value})
    rows.append({"pair_id": "cross_AB", "pair_type": "cross_group_same_condition",
                 "left_group": "A", "right_group": "B", "left_condition": "기준", "right_condition": "기준",
                 "left_image": "A_base.png", "right_image": "B_base.png", "status": "ok",
                 "ssim": .2, "lpips_similarity": .7})
    return rows


class AppearanceComparisonPlotTests(unittest.TestCase):
    def capture_plot(self, rows):
        """그래프 저장 직전의 축만 읽는다. 이미지 파일을 만들지 않는다."""
        captured = []

        def capture(figure, *args, **kwargs):
            ax = figure.axes[0]
            captured.append({"limits": ax.get_xlim(), "labels": [tick.get_text() for tick in ax.get_yticklabels()]})

        comparison = demo.angle_baseline_comparison(demo.parse_results({"rows": rows}).rows)
        with tempfile.TemporaryDirectory() as directory, patch.object(Figure, "savefig", capture):
            make_comparison_plot(comparison, {}, Path(directory))
        return captured[0]

    def test_negative_similarity_is_inside_visible_axis(self):
        captured = self.capture_plot(synthetic_rows())
        lower, upper = captured["limits"]
        self.assertLess(lower, -.25)
        self.assertGreater(upper, .7)

    def test_plot_labels_follow_condition_bucket_not_stale_pair_type(self):
        rows = synthetic_rows()
        rows[0]["pair_type"] = "cross_group_same_condition"
        captured = self.capture_plot(rows)
        self.assertEqual(captured["labels"][0], "A 기준-각도")
        self.assertEqual(captured["labels"][-1], "A-B 정면")


if __name__ == "__main__":
    unittest.main()
