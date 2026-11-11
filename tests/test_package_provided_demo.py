"""가짜 수치로 발표 그래프의 큰 분모·과도한 행 수 처리를 점검한다."""

import io
import json
from types import SimpleNamespace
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
    monkeypatch.setattr(package, "_setup_font", lambda: "fake Korean font")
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


def test_setup_font_uses_installed_family_without_default_fallback(monkeypatch):
    attempts = []

    def properties(*, family=None, fname=None):
        return SimpleNamespace(family=family, get_name=lambda: "Noto Sans CJK KR")

    def findfont(prop, *, fallback_to_default):
        attempts.append((prop.family, fallback_to_default))
        if prop.family == ["Noto Sans CJK KR"]:
            return "/fake-installed-font/noto.ttf"
        raise ValueError("fake family not installed")

    monkeypatch.setattr(package.font_manager, "FontProperties", properties)
    monkeypatch.setattr(package.font_manager, "findfont", findfont)
    with package.matplotlib.rc_context():
        assert package._setup_font() == "Noto Sans CJK KR"
        assert package.plt.rcParams["font.family"] == ["Noto Sans CJK KR", "DejaVu Sans"]
        assert package.plt.rcParams["svg.fonttype"] == "path"
    assert attempts == [(["NanumGothic"], False), (["Noto Sans CJK KR"], False)]


def test_missing_korean_fonts_fail_with_preparation_instructions(monkeypatch):
    findfont = Mock(side_effect=ValueError("fake family not installed"))
    monkeypatch.setattr(package.font_manager, "findfont", findfont)
    with pytest.raises(RuntimeError, match="한글 글꼴.*운영체제에 준비"):
        package._setup_font()
    assert findfont.call_count == len(package.KOREAN_FONT_FAMILIES)
    assert all(call.kwargs["fallback_to_default"] is False for call in findfont.call_args_list)


@pytest.mark.parametrize("plot", [package.condition_plot, package.scores_plot])
def test_each_plot_checks_font_before_creating_figure(plot, tmp_path, monkeypatch):
    setup = Mock(side_effect=RuntimeError("한글 글꼴 준비 필요"))
    create = Mock(side_effect=AssertionError("글꼴 확인 전에 그림을 만들면 안 됨"))
    monkeypatch.setattr(package, "_setup_font", setup)
    monkeypatch.setattr(package.plt, "subplots", create)
    with pytest.raises(RuntimeError, match="한글 글꼴"):
        plot(provided.parse_report(payload()), tmp_path)
    setup.assert_called_once()
    create.assert_not_called()


def test_missing_font_stops_before_creating_output(tmp_path, monkeypatch):
    input_file = tmp_path / "fake.json"
    input_file.write_text(json.dumps(payload()), encoding="utf-8")
    output = tmp_path / "new-output"
    monkeypatch.setattr(package, "_setup_font", Mock(side_effect=RuntimeError("한글 글꼴 준비 필요")))
    monkeypatch.setattr("sys.argv", ["package_provided_demo", "--results", str(input_file), "--output", str(output)])
    with pytest.raises(RuntimeError, match="한글 글꼴"):
        package.main()
    assert not output.exists()


def test_source_read_is_bounded_to_limit_plus_one(monkeypatch):
    sizes = []

    class RecordingReader(io.BytesIO):
        def read(self, size=-1):
            sizes.append(size)
            return super().read(size)

    reader = RecordingReader(b"fake provided data")
    source = SimpleNamespace(open=Mock(return_value=reader))
    monkeypatch.setattr(provided, "MAX_BYTES", 8)
    with pytest.raises(ValueError, match="허용 크기"):
        package._read_source(source)
    source.open.assert_called_once_with("rb")
    assert sizes == [9]


def test_oversize_input_stops_before_parse_font_and_output(tmp_path, monkeypatch):
    monkeypatch.setattr(provided, "MAX_BYTES", 32)
    input_file = tmp_path / "too-large.json"
    input_file.write_bytes(b"x" * 33)
    output = tmp_path / "new-output"
    parse = Mock(side_effect=AssertionError("크기 초과 파일을 파싱하면 안 됨"))
    setup = Mock(side_effect=AssertionError("크기 검사 전에 글꼴을 찾으면 안 됨"))
    monkeypatch.setattr(provided, "parse_report", parse)
    monkeypatch.setattr(package, "_setup_font", setup)
    monkeypatch.setattr("sys.argv", ["package_provided_demo", "--results", str(input_file), "--output", str(output)])
    with pytest.raises(ValueError, match="허용 크기.*초과"):
        package.main()
    assert not output.exists()
    parse.assert_not_called()
    setup.assert_not_called()


def test_manifest_records_reported_raw_file_flag_without_assuming_pair_count(tmp_path, monkeypatch):
    source = payload()
    source["provenance"]["raw_files_received"] = True
    input_file = tmp_path / "fake-five-pair.json"
    input_file.write_text(json.dumps(source), encoding="utf-8")
    output = tmp_path / "new-output"

    def fake_plot(_report, folder):
        for name in ("조건별_제공후보_집계", "제공점수_같은참가자"):
            (folder / f"{name}.png").write_bytes(b"fake plot bytes; no image computation")

    monkeypatch.setattr(package, "_setup_font", lambda: "fake Korean font")
    monkeypatch.setattr(package, "condition_plot", fake_plot)
    monkeypatch.setattr(package, "scores_plot", fake_plot)
    monkeypatch.setattr("sys.argv", ["package_provided_demo", "--results", str(input_file), "--output", str(output)])
    package.main()
    manifest = json.loads((output / "산출물_출처와파일목록.json").read_text())
    assert manifest["reported_raw_files_received"] is True
    assert "raw_49_pair_files_received" not in manifest
    exported = json.loads((output / "발표화면_입력용_제공결과.json").read_text())
    assert exported["reported_totals"]["pairs"] == 5
    assert manifest["new_score_calculation_performed"] is False
    assert manifest["new_identity_decisions_performed"] is False
