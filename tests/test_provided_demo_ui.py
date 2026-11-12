"""가짜 제공 숫자로 화면 분리·표시를 검증한다. 사진·모델은 사용하지 않는다."""

import builtins
import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


SCRIPT = "from tools.appearance_demo_ui import render_appearance_demo\nrender_appearance_demo()"
# 앱 자체가 아니라 업로드 위젯을 조작하는 테스트 API의 지원 여부를 확인한다.
requires_file_uploader = pytest.mark.skipif(
    not hasattr(AppTest, "file_uploader"),
    reason="설치된 Streamlit의 AppTest가 file_uploader를 지원하지 않아 업로드 화면 테스트를 건너뜁니다.",
)


def fake_report():
    """실험 결과가 아닌 화면 검사용 임의 수치·라벨이다."""
    return {
        "report_type": "provided_team_demo_v1",
        "provenance": {
            "author": "가상 제공자", "source_url": "https://example.test/provided",
            "pr_url": "https://example.test/review", "source_commit": "fake-commit",
            "reported_run_id": "fake-run", "reported_at": "2026-01-01",
            "model": "계산하지 않는 가짜 모델 표기", "preprocessing": "가짜 전처리 표기",
            "runtime": "가짜 실행 환경", "raw_files_received": False,
            "precision_note": "화면 검사용 임의 숫자",
        },
        "reported_totals": {"participants": 2, "images": 3, "pairs": 3,
                            "successful_pairs": 3, "failed_pairs": 0},
        "reported_thresholds": {"identity": .2, "ssim": .3, "lpips_similarity": .4,
                                "source_note": "제공 기준도 화면에서 계산에 쓰지 않음"},
        "summary_rows": [
            {"label": "가상 같은 그룹", "pairs": 2, "reported_identity_above": 1,
             "reported_warning": 1, "reported_appearance_exceed": 1, "reported_below_both": 0},
            {"label": "가상 다른 그룹", "pairs": 1, "reported_identity_above": 1,
             "reported_warning": 1, "reported_appearance_exceed": 0, "reported_below_both": 0},
        ],
        "condition_rows": [{"condition": "가상 조건", "pairs": 2, "reported_candidates": 1,
                            "identity_min": .1, "identity_max": .9}],
        "within_rows": [{"group": "가상 A", "condition": "가상 조건", "identity": .95,
                         "ssim": .15, "lpips_similarity": .25, "reported_result": "제공 원문 그대로"}],
        "cross_rows": [{"pair": "가상 A–B", "identity": .12, "ssim": .22,
                        "lpips_similarity": .32}],
        "review_notes": ["예시 메모이며 실제 인물의 결과가 아님"],
    }


def provided_app(payload=None):
    app = AppTest.from_string(SCRIPT).run()
    app.radio(key="demo_result_source").set_value("담당자 제공 통합 결과").run()
    if payload is not None:
        content = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
        app.file_uploader[0].set_value(("fake_provided.json", content, "application/json")).run()
    return app


def visible_text(app):
    # 차트 내부 직렬화보다 사용자에게 보이는 본문·안내를 확인한다.
    text = []
    for kind in ("title", "subheader", "caption", "info", "warning", "error", "text", "markdown"):
        text.extend(str(element.value) for element in app.get(kind))
    return "\n".join(text)


def test_default_source_keeps_existing_appearance_screen():
    app = AppTest.from_string(SCRIPT).run()
    assert not app.exception
    assert app.radio(key="demo_result_source").value == "기존 외형 결과"
    assert app.title[0].value == "우리 사진 · 외형 점수 시연"
    assert "담당자 제공 통합 결과" not in [item.value for item in app.title]


@requires_file_uploader
def test_default_source_uses_appearance_uploader_key():
    app = AppTest.from_string(SCRIPT).run()
    assert app.file_uploader[0].key == "appearance_demo_json"


def test_provided_screen_without_upload_does_not_show_existing_statistics():
    app = provided_app()
    assert not app.exception
    assert app.title[0].value == "우리 사진 · 담당자 제공 통합 결과"
    assert not app.dataframe and not app.get("vega_lite_chart")
    text = visible_text(app)
    assert "각도 변화와 다른 라벨 정면" not in text
    assert "YuNet" not in text


@requires_file_uploader
def test_provided_screen_uses_provided_uploader_key():
    app = provided_app()
    assert app.file_uploader[0].key == "provided_demo_json"


@requires_file_uploader
def test_provided_values_and_conflict_note_display_without_model_imports(monkeypatch):
    original_import = builtins.__import__

    def guard(name, globals=None, locals=None, fromlist=(), level=0):
        blocked = {"src.face", "src.metrics", "src.inspection", "src.alignment_only", "insightface"}
        if name in blocked or (name == "src" and any(item in {"face", "metrics", "inspection", "alignment_only"}
                                                    for item in fromlist or ())):
            raise AssertionError(f"제공 화면은 계산 모듈을 불러오면 안 됨: {name}")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guard)
    app = provided_app(fake_report())
    assert not app.exception and not app.error
    text = visible_text(app)
    assert "원본 CSV 미수신" in text
    assert "정답 라벨" in text and "합산하지 않습니다" in text
    assert "각도 변화와 다른 라벨 정면" not in text and "YuNet" not in text
    assert [item.value for item in app.metric] == ["2명", "3장", "3쌍", "3쌍", "0쌍"]
    within = next(item.value for item in app.dataframe if "사용자 그룹" in item.value.columns)
    cross = next(item.value for item in app.dataframe if "사용자 쌍 라벨" in item.value.columns)
    assert within.iloc[0]["제공 신원 점수"] == .95
    assert within.iloc[0]["제공 판정(원문)"] == "제공 원문 그대로"
    assert cross.iloc[0]["제공 신원 점수"] == .12
    assert pd.isna(cross.iloc[0]["제공 판정(원문)"])
    assert len(app.get("vega_lite_chart")) == 2
    assert len(app.get("download_button")) == 2


@requires_file_uploader
def test_null_provided_values_stay_blank_and_are_not_drawn_as_zero():
    payload = fake_report()
    payload["within_rows"][0].update(identity=None, ssim=None, lpips_similarity=None)
    app = provided_app(payload)
    assert not app.exception
    within = next(item.value for item in app.dataframe if "사용자 그룹" in item.value.columns)
    assert pd.isna(within.iloc[0]["제공 신원 점수"])
    assert pd.isna(within.iloc[0]["제공 SSIM"])
    assert len(app.get("vega_lite_chart")) == 1
    assert any("모두 미제공" in item.value for item in app.info)


@requires_file_uploader
def test_provided_chart_keeps_numeric_row_order_and_original_numbers_after_missing_values():
    import pyarrow as pa

    payload = fake_report()
    template = payload["within_rows"][0]
    missing_indices = {3, 10}
    payload["within_rows"] = [
        dict(template, condition=f"가상 조건 {index + 1}",
             identity=None if index in missing_indices else (index + 1) / 100)
        for index in range(20)
    ]
    payload["reported_totals"].update(pairs=21, successful_pairs=21)
    payload["summary_rows"][0].update(pairs=20, reported_appearance_exceed=19)
    payload["condition_rows"][0]["pairs"] = 20
    app = provided_app(payload)
    assert not app.exception and not app.error

    chart = app.get("vega_lite_chart")[0]
    spec = json.loads(chart.proto.spec)
    dataset = next(item for item in chart.proto.datasets if item.name == spec["data"]["name"])
    frame = pa.ipc.open_stream(dataset.data.data).read_all().to_pandas()
    expected_rows = [index + 1 for index in range(20) if index not in missing_indices]
    # 문자열 범주 1, 10, 11, ... 대신 숫자 순서로 정렬되며 결측 행 번호도 당기지 않는다.
    assert pd.api.types.is_integer_dtype(frame["제공 행"])
    assert frame["제공 행"].tolist() == expected_rows
    assert sorted(frame["제공 행"].tolist()) == expected_rows
    assert frame["제공 신원 점수"].tolist() == [row / 100 for row in expected_rows]
    assert 4 not in expected_rows and 11 not in expected_rows
    assert expected_rows[-1] == 20


@requires_file_uploader
def test_invalid_provided_json_shows_error_without_old_result_or_downloads():
    app = provided_app(b"{")
    assert not app.exception
    assert len(app.error) == 1 and "제공 결과를 읽을 수 없습니다" in app.error[0].value
    assert not app.dataframe and not app.get("download_button")


@requires_file_uploader
def test_source_switch_does_not_reuse_prior_appearance_result():
    app = AppTest.from_string(SCRIPT).run()
    old = {"input_variant": "face_aligned_112", "detector": {"name": "YuNet"},
           "rows": [{"pair_id": "fake_old", "group": "OLD", "condition": "각도",
                     "baseline_image": "old_base.png", "comparison_image": "old_angle.png",
                     "status": "ok", "ssim": .11, "lpips_similarity": .22}]}
    app.file_uploader[0].set_value(("fake_old.json", json.dumps(old).encode(), "application/json")).run()
    assert not app.exception and app.dataframe
    app.radio(key="demo_result_source").set_value("담당자 제공 통합 결과").run()
    assert not app.exception and not app.dataframe
    assert app.file_uploader[0].key == "provided_demo_json"
    assert "YuNet" not in visible_text(app)
    assert "입력 버전:" not in visible_text(app)
