"""팀원 사진 49쌍 일괄 검사 스크립트 테스트 (모델·사진 없이 실행됨)."""

import json
from collections import Counter
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import score_selfie_identity as sel  # noqa: E402

from src import inspection as ins  # noqa: E402

THR = {"identity": 0.268, "ssim": 0.388, "lpips_sim": 0.786}


def write(tmp_path, doc):
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def test_read_pairs_both_formats(tmp_path):
    doc = {"pairs": [
        {"pair_id": "W1", "pair_type": sel.WITHIN, "left_group": "H", "right_group": "H",
         "left_condition": "기준", "right_condition": "각도", "left_image": "112/H_기준.png", "right_image": "112/H_각도.png"},
        {"pair_id": "C1", "left_group": "H", "right_group": "L", "left_condition": "각도", "right_condition": "각도",
         "left_image": "112/H_각도.png", "right_image": "112/L_각도.png"},
    ]}
    pairs = sel.read_pairs(write(tmp_path, doc))
    assert [(p["left"], p["right"], p["pair_type"], p["condition"]) for p in pairs] == [
        ("H_기준", "H_각도", sel.WITHIN, "기준 → 각도"), ("H_각도", "L_각도", sel.CROSS, "각도")]

    legacy = {"rows": [{"pair_id": "M_모자", "group": "M", "condition": "모자",
                        "baseline_image": "112/M_기준.png", "comparison_image": "112/M_모자.png"}]}
    (p,) = sel.read_pairs(write(tmp_path, legacy))
    assert (p["pair_type"], p["left"], p["right"]) == (sel.WITHIN, "M_기준", "M_모자")


def test_read_pairs_rejects_duplicates_and_unknown_type(tmp_path):
    row = {"pair_id": "A", "pair_type": sel.CROSS, "left_image": "a.png", "right_image": "b.png"}
    with pytest.raises(ValueError):
        sel.read_pairs(write(tmp_path, {"pairs": [row, row]}))
    with pytest.raises(ValueError):
        sel.read_pairs(write(tmp_path, {"pairs": [{**row, "pair_type": "other"}]}))


def test_images_found_by_name_in_subfolders(tmp_path):
    (tmp_path / "112").mkdir()
    (tmp_path / "112" / "H_기준.png").write_bytes(b"x")
    (tmp_path / "H_각도.jpg").write_bytes(b"x")
    images = sel.index_images(tmp_path)
    assert set(images) == {"H_기준", "H_각도"}
    sel.check_inputs([{"left": "H_기준", "right": "H_각도"}], images)
    with pytest.raises(FileNotFoundError, match="L_각도"):
        sel.check_inputs([{"left": "H_기준", "right": "L_각도"}], images)
    (tmp_path / "H_기준.jpg").write_bytes(b"x")
    with pytest.raises(ValueError):
        sel.index_images(tmp_path)


def test_score_all_and_summary_match_blindspot_definition():
    pairs = [
        {"pair_id": "W_blind", "pair_type": sel.WITHIN, "condition": "조명", "left": "a", "right": "b"},
        {"pair_id": "W_caught", "pair_type": sel.WITHIN, "condition": "표정", "left": "a", "right": "c"},
        {"pair_id": "W_noface", "pair_type": sel.WITHIN, "condition": "각도", "left": "a", "right": "d"},
        {"pair_id": "C_ok", "pair_type": sel.CROSS, "condition": "각도", "left": "a", "right": "e"},
    ]
    nan = math.nan
    scores = {  # (신원, SSIM 크롭, 1−LPIPS 크롭)
        "b": (0.6, 0.2, 0.6),  # 같은 사람 + 외형 통과 → 사각지대 (⚠️)
        "c": (0.7, 0.5, 0.9),  # 외형 초과 (❌), 신원도 기준 이상
        "d": (nan, 0.1, 0.1),  # 얼굴 미검출 → 판정 불가
        "e": (0.05, 0.1, 0.3),  # 다른 사람 → 통과
    }

    def fake(left, right):
        i, s, l = scores[right]
        return {"identity": i, "ssim_full": nan, "lpips_sim_full": nan, "ssim_crop": s, "lpips_sim_crop": l}

    rows = sel.score_all(pairs, {k: k for k in "abcde"}, fake, THR, "crop")
    assert [r["verdict"] for r in rows] == [ins.IDENTITY, ins.APPEARANCE, ins.UNKNOWN, ins.PASS]

    within, cross = sel.summarize(rows, THR, "crop")
    assert within["쌍 수"] == 3 and within["신원 기준 이상"] == 2 and within["외형 검사 통과"] == 2
    assert within[ins.VERDICT_NAMES[ins.IDENTITY]] == 1  # 사각지대 1쌍
    assert cross["신원 기준 이상"] == 0 and cross[ins.VERDICT_NAMES[ins.PASS]] == 1


def test_default_thresholds_are_pair_and_crop():
    thr = ins.default_thresholds(ins.load_config(), ins.MODE_PAIR, "crop")
    assert thr["identity"] == pytest.approx(0.2681, abs=1e-4)
    assert thr["ssim"] == pytest.approx(0.3881, abs=1e-4)
    assert thr["lpips_sim"] == pytest.approx(0.7860, abs=1e-4)


def test_build_pairs_matches_team_49_pair_rule():
    # 팀원 사진 구성: H·L은 모자 없음, M·S는 모자 있음 → 같은 사람 18쌍 + 다른 사람 31쌍
    names = [f"{g}_{c}" for g in "HLMS" for c in sel.CONDITIONS if c != "모자" or g in "MS"]
    pairs = sel.build_pairs(names)
    kinds = Counter(p["pair_type"] for p in pairs)
    assert len(pairs) == 49 and kinds[sel.WITHIN] == 18 and kinds[sel.CROSS] == 31
    assert all(p["left"].endswith("_기준") for p in pairs if p["pair_type"] == sel.WITHIN)
    cross = [p for p in pairs if p["pair_type"] == sel.CROSS]
    assert all(p["left"].split("_")[1] == p["right"].split("_")[1] for p in cross)  # 같은 조건끼리
    assert [p["pair_id"] for p in cross if p["condition"] == "모자"] == ["M-S_모자"]
    assert len({p["pair_id"] for p in pairs}) == 49


def test_build_pairs_rejects_bad_names_and_missing_base():
    with pytest.raises(ValueError):
        sel.build_pairs(["H_기준", "H_웃음"])
    with pytest.raises(ValueError, match="H"):
        sel.build_pairs(["H_각도"])


def test_photo_names_with_spaces_are_matched(tmp_path):
    (tmp_path / "L _기준.jpeg").write_bytes(b"x")
    (tmp_path / "L_ 각도.jpeg").write_bytes(b"x")
    assert set(sel.index_images(tmp_path)) == {"L_기준", "L_각도"}


def test_existing_output_folder_is_rejected_before_scoring(tmp_path):
    from datetime import datetime

    existing = tmp_path / "out"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        sel.resolve_out_dir(str(existing), datetime.now())
    assert sel.resolve_out_dir(str(tmp_path / "new"), datetime.now()) == tmp_path / "new"
    default = sel.resolve_out_dir(None, datetime(2026, 11, 12, 9, 30, 0))
    assert default.parent.name == "results" and default.name == "selfie_identity_20261112_093000"
