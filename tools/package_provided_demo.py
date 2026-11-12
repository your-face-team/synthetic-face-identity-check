"""담당자가 제공한 수치로 발표 표·그래프를 만든다. 사진·모델·판정 계산은 사용하지 않는다."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime
import hashlib
from html import escape
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".venv/matplotlib-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

from src import provided_demo_report as provided
from src.plotting import label, style_axes

MAX_PLOT_ROWS = 100
KOREAN_FONT_FAMILIES = ("NanumGothic", "Noto Sans CJK KR", "AppleGothic", "Malgun Gothic", "Pretendard")


def _setup_font():
    """설치된 한글 글꼴만 찾는다. 설치 명령을 실행하는 공통 설정은 호출하지 않는다."""
    for family in KOREAN_FONT_FAMILIES:
        try:
            path = font_manager.findfont(font_manager.FontProperties(family=[family]), fallback_to_default=False)
            selected = font_manager.FontProperties(fname=path).get_name()
        except (OSError, ValueError, RuntimeError):
            continue
        plt.rcParams.update({"font.family": [selected, "DejaVu Sans"], "axes.unicode_minus": False,
                             "svg.fonttype": "path", "font.size": 12})
        return selected
    raise RuntimeError("한글 글꼴을 찾지 못했습니다. NanumGothic, Noto Sans CJK KR, AppleGothic, "
                       "Malgun Gothic, Pretendard 중 하나를 운영체제에 준비한 뒤 다시 실행해 주세요. "
                       "이 도구는 글꼴을 다운로드하거나 설치하지 않습니다.")


def _read_source(path):
    """허용 크기보다 1바이트까지만 읽고 파싱·출력 생성 전에 제한을 확인한다."""
    with path.open("rb") as source:
        raw = source.read(provided.MAX_BYTES + 1)
    if len(raw) > provided.MAX_BYTES:
        raise ValueError("제공 결과 파일이 허용 크기(10MB)를 초과했습니다. 출력 폴더를 생성하지 않았습니다.")
    return raw


def condition_plot(report, output):
    """제공자가 보고한 조건별 후보 수와 분모를 그대로 표시한다."""
    _setup_font()
    rows = report.data["condition_rows"]
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.subplots_adjust(left=.14, right=.94, top=.80, bottom=.25)
    style_axes(ax)
    ys = list(range(len(rows)))
    totals = [r["pairs"] for r in rows]
    counts = [r["reported_candidates"] for r in rows]
    ax.barh(ys, totals, color="#e2e8f0", height=.62, label=label("조건별 전체 쌍"))
    ax.barh(ys, counts, color="#2563eb", height=.62, label=label("보고된 사각지대 후보 쌍"))
    ax.set_yticks(ys, [label(r["condition"]) for r in rows])
    ax.invert_yaxis()
    maximum = max([1, *totals])
    ax.set_xlim(0, maximum * 1.20)
    # 제공된 분모가 커도 눈금을 분모 개수만큼 만들지 않는다.
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    for y, total, count in zip(ys, totals, counts):
        ax.text(total + maximum * .035, y, label(f"{count}/{total}쌍"), va="center", fontsize=13)
    ax.set_xlabel(label("쌍 수 · 같은 참가자 조건 변경 자료"))
    ax.legend(loc="lower right", frameon=False)
    fig.suptitle(label("조건별 외형 검사 사각지대 후보"), fontsize=20, fontweight="bold", y=.95)
    fig.text(.5, .85, label(f"같은 참가자 {sum(totals)}쌍 중 {sum(counts)}쌍 · 지오가 제공한 시연 결과"), ha="center", fontsize=13)
    totals_reported = report.data["reported_totals"]
    fig.text(.07, .09, label("담당자 제공 집계의 시각화. 이 도구는 얼굴 비교나 기준값 판정을 다시 수행하지 않음.\n"
                            f"{totals_reported['participants']}명·사진 {totals_reported['images']}장을 반복 사용한 시연이며, 일반적인 유출률·검사 성능을 뜻하지 않음."), fontsize=11, linespacing=1.7)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"조건별_제공후보_집계.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


def scores_plot(report, output):
    """이미 제공된 세 지표를 독립 축에 표시한다. 서로의 크기나 판정은 비교하지 않는다."""
    _setup_font()
    rows = report.data["within_rows"]
    fig, axes = plt.subplots(1, 3, figsize=(14, max(8, len(rows) * .34)), sharey=True)
    fig.subplots_adjust(left=.12, right=.95, top=.83, bottom=.23, wspace=.25)
    ys = list(range(len(rows)))
    for ax, (key, title) in zip(axes, (("identity", "신원 점수 · 지오 제공"),
                                      ("ssim", "SSIM · 지오 제공"),
                                      ("lpips_similarity", "1-LPIPS · 지오 제공"))):
        style_axes(ax)
        values = [r.get(key) for r in rows]
        valid = [(y, value) for y, value in zip(ys, values) if value is not None]
        if valid:
            ax.scatter([v for _, v in valid], [y for y, _ in valid], color="#2563eb", s=35, zorder=3)
            for y, value in valid:
                ax.annotate(label(f"{value:.4f}"), (value, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
        low = min([0., *[v for _, v in valid]])
        high = max([1., *[v for _, v in valid]])
        ax.set_xlim(low - .02 if low < 0 else 0, high + .24)
        ax.set_title(label(title), fontsize=13, pad=12)
        ax.set_xlabel(label("제공된 점수"))
    axes[0].set_yticks(ys, [label(f"{r['group']} {r['condition']}") for r in rows])
    axes[0].invert_yaxis()
    fig.suptitle(label(f"같은 참가자 {len(rows)}쌍 · 제공 점수 확인"), fontsize=20, fontweight="bold", y=.96)
    fig.text(.5, .89, label("세 지표는 서로 다른 척도이므로 각 열 안에서만 읽습니다."), ha="center", fontsize=12)
    coverage = ("원본 CSV는 미수신. 제공되지 않은 다른 참가자 점수를 보간하거나 전체 분포를 추정하지 않음."
                if not report.data["provenance"]["raw_files_received"]
                else "제공 원자료의 수치만 표시. 판정·점수 계산은 이 도구가 수행하지 않음.")
    fig.text(.07, .06, label("제공된 수치를 표시한 자료. 실제 얼굴·모델은 읽지 않았고 판정도 재계산하지 않음.\n" + coverage), fontsize=11, linespacing=1.7)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"제공점수_같은참가자.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    """제공 JSON을 검증해 표·그래프·HTML과 출처 파일 목록을 새 폴더에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = _read_source(args.results)
    report = provided.parse_report(raw)
    if max(len(report.data["within_rows"]), len(report.data["condition_rows"])) > MAX_PLOT_ROWS:
        raise ValueError("한 그래프는 100행 이하의 제공 자료만 지원합니다. 전체 표는 화면·HTML로 확인해 주세요.")
    _setup_font()
    args.output.mkdir(parents=True, exist_ok=False)
    condition_plot(report, args.output)
    scores_plot(report, args.output)
    figures = []
    for name in ("조건별_제공후보_집계", "제공점수_같은참가자"):
        data = base64.b64encode((args.output / f"{name}.png").read_bytes()).decode("ascii")
        figures.append(f'<figure><img style="width:100%;height:auto" alt="{escape(name)}" src="data:image/png;base64,{data}"></figure>')
    html = provided.build_html_report(report).replace("</body>", "\n".join(figures) + "</body>")
    (args.output / "지오제공결과_발표보고서.html").write_text(html, encoding="utf-8")
    (args.output / "발표화면_입력용_제공결과.json").write_text(provided.export_json(report), encoding="utf-8")
    manifest = {"source_file": args.results.name, "source_sha256": hashlib.sha256(raw).hexdigest(),
                "generated_at": datetime.now().astimezone().isoformat(),
                "new_score_calculation_performed": False, "new_identity_decisions_performed": False,
                "reported_raw_files_received": report.data["provenance"]["raw_files_received"],
                "files": [{"file": p.name, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                          for p in sorted(args.output.iterdir()) if p.is_file()]}
    (args.output / "산출물_출처와파일목록.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "source_sha256": manifest["source_sha256"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
