"""가짜 수치로 발표 그래프의 큰 분모·과도한 행 수 처리를 점검한다."""

import json
from unittest.mock import Mock

import pytest
from matplotlib.figure import Figure

from src import provided_demo_report as provided
from tools import package_provided_demo as package
from test_provided_demo_report import payload


def larger_report(total=1000):
    source = payload()
    source["reported_totals"].update(pairs=total, successful_pairs=total)
    source["summary_rows"][1].update(pairs=total - 3, reported_below_both=total - 4)
    return source


def test_large_reported_denominator_has_bounded_axis_ticks(tmp_path, monkeypatch):
    source = larger_report()
    source["condition_rows"][0]["pairs"] = 1000
    captured = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *args, **kwargs: captured.append(len(fig.axes[0].get_xticks())))
    package.condition_plot(provided.parse_report(source), tmp_path)
    assert captured and max(captured) <= 10


def test_excessive_plot_rows_stop_before_creating_output(tmp_path, monkeypatch):
    source = larger_report()
    template = source["within_rows"][0]
    source["within_rows"] = [dict(template, condition=f"fake-{i}") for i in range(101)]
    input_file = tmp_path / "fake.json"
    input_file.write_text(json.dumps(source), encoding="utf-8")
    output = tmp_path / "new-output"
    draw = Mock(side_effect=AssertionError("그림 생성 전에 멈춰야 함"))
    monkeypatch.setattr(package, "condition_plot", draw)
    monkeypatch.setattr("sys.argv", ["package_provided_demo", "--results", str(input_file), "--output", str(output)])
    with pytest.raises(ValueError, match="100행"):
        package.main()
    assert not output.exists()
    draw.assert_not_called()
