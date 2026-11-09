"""기존 외형 점수로 조건별 전체 비교 자료를 만든다. 사진·신원 모델은 읽지 않는다."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime
import hashlib
from html import escape
import json
import os
from pathlib import Path

# 그래프 캐시와 글꼴 설정은 프로젝트 내부에서만 사용한다.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".venv/matplotlib-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from src import appearance_demo as demo
from src.plotting import DIFF_COLOR, SAME_COLOR, label, style_axes


def make_comparison_plot(comparison, metadata, output):
    """조건의 모든 점을 표시하고, 미완성 자료에서는 분리 결론을 쓰지 않는다."""
    font_path = Path("/Users/ijo-eun/Library/Fonts/Pretendard-Regular.otf")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=str(font_path)).get_name(), "DejaVu Sans"]
    plt.rcParams.update({"axes.unicode_minus": False, "svg.fonttype": "path", "font.size": 12})
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.subplots_adjust(left=.23, right=.94, top=.80, bottom=.31)
    style_axes(ax)
    positions, ticks = [], []
    for group_rows, color, same in ((comparison["within_rows"], SAME_COLOR, True),
                                    (comparison["cross_rows"], DIFF_COLOR, False)):
        for row in group_rows:
            index = len(positions)
            positions.append(index)
            ticks.append(label(f"{row['left_group']} 기준-각도" if same else f"{row['left_group']}-{row['right_group']} 정면"))
            if row["status"] == "ok":
                ax.scatter(row["lpips_similarity"], index, color=color, s=70, zorder=3)
                ax.annotate(label(f"{row['lpips_similarity']:.3f}"), (row["lpips_similarity"], index),
                            xytext=(8, 0), textcoords="offset points", va="center", fontsize=11)
    ax.set_yticks(positions, ticks)
    ax.invert_yaxis()
    values = [row["lpips_similarity"] for key in ("within_rows", "cross_rows")
              for row in comparison[key] if row["status"] == "ok"]
    lower, upper = min([0.0, *values]), max([1.0, *values])
    span = upper - lower
    # 1−LPIPS의 음수도 유효하다. 축 밖으로 점을 숨기지 않는다.
    ax.set_xlim(lower - .02 * span if lower < 0 else 0, upper + .10 * span)
    ax.set_xlabel(label("1−LPIPS (높을수록 외형이 유사함)"), labelpad=12)
    fig.suptitle(label("기준-각도와 다른 라벨 정면의 전체 조건 비교"), y=.97, fontsize=20, fontweight="bold")
    if comparison["comparable"]:
        verdict = "각도 쌍의 점수가 정면 대조 쌍보다 모두 낮음" if comparison["all_lower"] else "모든 각도 쌍이 낮다는 주장은 성립하지 않음"
    else:
        verdict = "누락·실패 또는 구성 불일치: 전체 순서 결론을 산출하지 않음"
    fig.text(.5, .91, label(verdict), ha="center", color="#374151", fontsize=13)
    fig.text(.08, .15, label("촬영자 구분은 사용자 라벨. 입력 자료 중 요청한 두 조건의 전체 조합을 보는 사후 탐색 집계.\n"
                            "사진을 반복 사용했으므로 독립 표본 실험·신원 검사·안전성 판정이 아님."),
             color="#374151", fontsize=11, linespacing=1.6)
    fig.text(.08, .04, label(f"입력 버전: {demo.input_variant_label(metadata)}. 신원 점수는 포함하지 않은 외형 집계."),
             color="#7c2d12", fontsize=11)
    fig.savefig(output / "각도_정면_전체비교.png", dpi=200, facecolor="white")
    fig.savefig(output / "각도_정면_전체비교.svg", facecolor="white")
    plt.close(fig)


def main():
    """검증된 JSON에서 집계·그래프·사진 없는 HTML을 만들고 원문 해시를 남긴다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.results.read_bytes()
    results = demo.parse_results(source)
    comparison = demo.angle_baseline_comparison(results.rows)
    # 기존 발표 파일을 덮어쓰지 않도록 새 폴더에만 저장한다.
    args.output.mkdir(parents=True, exist_ok=False)
    make_comparison_plot(comparison, results.metadata, args.output)
    provenance = {"source_file": args.results.name, "source_sha256": hashlib.sha256(source).hexdigest(),
                  "aggregated_at": datetime.now().astimezone().isoformat(), "new_score_calculation_performed": False,
                  "input_variant": results.metadata.get("input_variant"), "detector": results.metadata.get("detector"),
                  "identity_comparison_performed": False, "analysis_type": "post_hoc_descriptive_condition_comparison"}
    (args.output / "조건별_전체비교_집계.json").write_text(
        json.dumps({"provenance": provenance, "comparison": comparison}, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8")
    png = base64.b64encode((args.output / "각도_정면_전체비교.png").read_bytes()).decode("ascii")
    figure = (f"<h2>조건별 전체 비교 그래프</h2><p>{escape(comparison['scope_note'])}</p>"
              f"<img style='width:100%;height:auto' alt='기준-각도와 다른 라벨 정면 조건의 모든 외형 점수' src='data:image/png;base64,{png}'>")
    report = demo.build_html_report(results).replace("<h2>전체 비교 결과</h2>", figure + "<h2>전체 비교 결과</h2>")
    (args.output / "전체조건비교_발표보고서.html").write_text(report, encoding="utf-8")
    listing = [{"file": path.name, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
               for path in sorted(args.output.iterdir()) if path.is_file()]
    (args.output / "산출물_파일목록.json").write_text(json.dumps(listing, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "complete": comparison["complete"],
                      "all_lower": comparison["all_lower"], "source_sha256": provenance["source_sha256"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
