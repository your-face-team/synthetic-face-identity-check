"""통합 검사 도구의 판정 규칙·기본 기준값·보고서 테스트 (모델 없이 실행됨)."""

import json
import math

import pytest

from src import inspection as ins

THR = {"identity": 0.268, "ssim": 0.5, "lpips_sim": 0.6}
NAN = math.nan


@pytest.mark.parametrize("identity, ssim, lpips_sim, expected", [
    (0.1, 0.1, 0.1, ins.PASS),  # 모두 기준 아래
    (0.1, 0.5, 0.1, ins.APPEARANCE),  # SSIM만 기준과 같음 (이상이면 초과)
    (0.1, 0.1, 0.6, ins.APPEARANCE),  # 1−LPIPS만 기준과 같음 (OR 규칙)
    (0.9, 0.9, 0.9, ins.APPEARANCE),  # 외형과 신원 모두 초과면 외형 초과가 먼저
    (0.268, 0.1, 0.1, ins.IDENTITY),  # 외형 통과, 신원은 기준과 같음
    (NAN, 0.1, 0.1, ins.UNKNOWN),  # 얼굴을 못 찾으면 통과로 처리하지 않음
    (NAN, NAN, NAN, ins.UNKNOWN),  # 짝을 못 찾은 폴더 검색 행
    (NAN, 0.9, 0.1, ins.APPEARANCE),  # 신원을 못 구해도 외형 초과는 그대로
])
def test_judge(identity, ssim, lpips_sim, expected):
    assert ins.judge(identity, ssim, lpips_sim, THR) == expected


def test_identity_default_follows_mode():
    config = ins.load_config()
    assert ins.default_thresholds(config, ins.MODE_PAIR, "full")["identity"] == pytest.approx(0.268, abs=0.001)
    assert ins.default_thresholds(config, ins.MODE_SEARCH, "full")["identity"] == pytest.approx(0.375, abs=0.001)


@pytest.mark.parametrize("version, identity, ssim, lpips_sim, mode, expected", [
    # 실험 ④ pair_eval.csv의 실제 점수 (숫자만, 이미지 없음). 주 유출 쌍은 안내서가 놓치고 신원 검사가 잡는다
    ("full", 0.448121925, 0.07623126644, 0.5664291382, ins.MODE_SEARCH, ins.IDENTITY),
    ("crop", 0.448121925, 0.1200590347, 0.590221405, ins.MODE_SEARCH, ins.IDENTITY),
    # 기준 아래 유출 쌍: 안내서(크롭 OR)가 잡은 유일한 쌍 (실험 ④의 det_or_crop=TRUE)
    ("crop", 0.3607983623, 0.3972439568, 0.7391878366, ins.MODE_SEARCH, ins.APPEARANCE),
    ("full", 0.3607983623, 0.1320533378, 0.6484559178, ins.MODE_SEARCH, ins.PASS),
    # 같은 쌍도 1:1 기준에서는 신원 기준 초과
    ("full", 0.3607983623, 0.1320533378, 0.6484559178, ins.MODE_PAIR, ins.IDENTITY),
])
def test_real_thresholds_match_experiment4(version, identity, ssim, lpips_sim, mode, expected):
    thresholds = ins.default_thresholds(ins.load_config(), mode, version)
    assert ins.judge(identity, ssim, lpips_sim, thresholds) == expected


def test_appearance_default_follows_version():
    config = {
        "default_model": "m",
        "identity": {"m": {"pair": 0.2, "search": 0.3}},
        "appearance": {"full": {"ssim": 0.1, "lpips_sim": 0.2}, "crop": {"ssim": 0.3, "lpips_sim": None}},
    }
    assert ins.default_thresholds(config, ins.MODE_PAIR, "full")["ssim"] == 0.1
    crop = ins.default_thresholds(config, ins.MODE_PAIR, "crop")
    assert crop["ssim"] == 0.3
    assert ins.missing_thresholds(crop) == ["lpips_sim"]


def test_config_is_valid_json():
    config = json.loads(ins.CONFIG_PATH.read_text(encoding="utf-8"))
    assert config["default_model"] in config["identity"]


def test_judge_rows_uses_selected_version_without_rescoring():
    row = {"query": "a", "reference": "b", "identity": 0.1,
           "ssim_full": 0.9, "lpips_sim_full": 0.1, "ssim_crop": 0.1, "lpips_sim_crop": 0.1}
    assert ins.judge_rows([row], THR, "full")[0]["verdict"] == ins.APPEARANCE
    assert ins.judge_rows([row], THR, "crop")[0]["verdict"] == ins.PASS
    assert "verdict" not in row


def test_report_has_scores_and_thresholds_but_no_images():
    rows = ins.judge_rows([{"query": "<script>.jpg", "reference": None, "identity": NAN,
                            "ssim_full": NAN, "lpips_sim_full": NAN, "ssim_crop": NAN, "lpips_sim_crop": NAN},
                           {"query": "s.jpg", "reference": "o.jpg", "identity": 0.4,
                            "ssim_full": 0.2, "lpips_sim_full": 0.3, "ssim_crop": 0.2, "lpips_sim_crop": 0.3}],
                          THR, "full")
    report = ins.build_report(rows, THR, ins.MODE_SEARCH, "full", "buffalo_l")
    assert "<script>.jpg" not in report and "&lt;script&gt;.jpg" in report  # 파일 이름을 그대로 넣지 않음
    assert "0.2680" in report and "0.4000" in report
    assert ins.VERDICT_NAMES[ins.IDENTITY] in report
    assert "<img" not in report and "base64" not in report
