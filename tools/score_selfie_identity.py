"""팀원 사진 49쌍을 통합 검사 도구와 같은 방식으로 한 번에 검사한다 (한 쌍 비교).

실행:
    HOME="$PWD/.venv/home" TORCH_HOME="$PWD/.venv/torch_home" \\
    .venv/bin/python tools/score_selfie_identity.py --pairs <49쌍 목록 JSON> --images <사진 폴더>

- 49쌍 목록 (선택): 팀원이 만든 comparison_pairs49.json 또는 scores_colab49.json (pairs 또는 rows 항목).
  없으면 사진 이름으로 팀원 노트북 06과 같은 규칙의 쌍을 만든다 (build_pairs 참고).
- 사진 폴더: '그룹_조건' 이름의 사진 (예: H_기준.jpeg). 하위 폴더도 찾고, 이름의 공백은 무시한다.
- 점수와 판정은 src/inspection.py의 score_pair·judge를 그대로 쓴다 (도구 화면과 같은 계산).
- 결과는 results/ 아래에 점수 표만 저장한다. 얼굴 사진이나 크롭은 저장하거나 표시하지 않는다.
"""

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src import inspection as ins  # noqa: E402  판정 규칙만 쓰므로 여기서는 무거운 패키지를 불러오지 않는다

WITHIN = "within_group_condition_change"  # 같은 사람(같은 그룹) · 조건 변경
CROSS = "cross_group_same_condition"  # 다른 사람(다른 그룹) · 같은 조건
TYPE_NAMES = {WITHIN: "같은 사람 · 조건 변경", CROSS: "다른 사람 · 같은 조건"}
SCORE_KEYS = ("identity", "ssim_full", "lpips_sim_full", "ssim_crop", "lpips_sim_crop")
# 조건 순서와 기준 사진 이름은 팀원 도구(tools/prepare_demo_photos.py)와 같다
CONDITIONS = ("기준", "각도", "표정", "조명", "안경", "모자")
BASE = "기준"


# ---------------------------------------------------------------
# 입력 읽기
# ---------------------------------------------------------------
def photo_key(stem):
    """파일 이름을 비교용으로 정리한다: 한글 자모 합치기(NFC) + 공백 제거 (예: 'L _기준' → 'L_기준')."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", stem))


def build_pairs(names):
    """'그룹_조건' 사진 이름으로 비교 쌍을 만든다 (팀원 노트북 06의 49쌍과 같은 규칙).

    - 같은 사람: 그룹마다 기준 사진 ↔ 나머지 조건 사진
    - 다른 사람: 같은 조건의 사진이 있는 그룹끼리 모든 조합 (기준끼리 포함)
    """
    photos = {}
    for name in names:
        match = re.fullmatch(r"([A-Za-z0-9]+)_(" + "|".join(CONDITIONS) + r")", name)
        if not match:
            raise ValueError(f"'그룹_조건' 형식이 아닌 사진 이름: {name}")
        photos[(match.group(1).upper(), match.group(2))] = name
    groups = sorted({g for g, _ in photos})
    missing_base = [g for g in groups if (g, BASE) not in photos]
    if missing_base:
        raise ValueError(f"기준 사진이 없는 그룹: {', '.join(missing_base)}")

    pairs = []
    for g in groups:
        for cond in CONDITIONS[1:]:
            if (g, cond) in photos:
                pairs.append({"pair_id": f"{g}_{BASE}-{cond}", "pair_type": WITHIN, "condition": f"{BASE} → {cond}",
                              "left": photos[(g, BASE)], "right": photos[(g, cond)]})
    for cond in CONDITIONS:
        for a, b in combinations([g for g in groups if (g, cond) in photos], 2):
            pairs.append({"pair_id": f"{a}-{b}_{cond}", "pair_type": CROSS, "condition": cond,
                          "left": photos[(a, cond)], "right": photos[(b, cond)]})
    return pairs


def read_pairs(path):
    """49쌍 목록을 읽어 [{pair_id, pair_type, left, right, condition}] 목록을 돌려준다.

    팀원 결과 파일의 두 형식을 모두 읽는다.
    - 통합 형식: left_image/right_image, left_group/right_group, pair_type
    - 예전 18쌍 형식: baseline_image/comparison_image, group, condition
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    raw = doc.get("pairs", doc.get("rows")) if isinstance(doc, dict) else None
    if not isinstance(raw, list) or not raw:
        raise ValueError("목록 파일에 pairs 또는 rows 항목이 없습니다.")
    pairs, seen = [], set()
    for k, item in enumerate(raw, start=1):
        if "baseline_image" in item:
            left, right = item["baseline_image"], item["comparison_image"]
            left_group = right_group = item.get("group")
            condition = item.get("condition")
        else:
            left, right = item["left_image"], item["right_image"]
            left_group, right_group = item.get("left_group"), item.get("right_group")
            lc, rc = item.get("left_condition"), item.get("right_condition")
            condition = lc if lc == rc else f"{lc} → {rc}"
        pair_type = item.get("pair_type") or (WITHIN if left_group == right_group else CROSS)
        if pair_type not in TYPE_NAMES:
            raise ValueError(f"{k}번째 쌍: 알 수 없는 비교 유형 {pair_type}")
        pair_id = item.get("pair_id") or f"pair_{k:02d}"
        if pair_id in seen:
            raise ValueError(f"비교 번호가 중복됩니다: {pair_id}")
        seen.add(pair_id)
        pairs.append({"pair_id": pair_id, "pair_type": pair_type, "condition": condition,
                      "left": photo_key(Path(left).stem), "right": photo_key(Path(right).stem)})
    return pairs


def index_images(folder):
    """사진 폴더에서 '정리한 파일 이름(확장자 제외) → 경로' 표를 만든다. 같은 이름이 두 개면 오류."""
    found = {}
    for path in ins.list_images(folder):
        key = photo_key(path.stem)
        if key in found:
            raise ValueError(f"같은 이름의 사진이 두 개 있습니다: {found[key].name}, {path.name}")
        found[key] = path
    return found


def check_inputs(pairs, images):
    """목록의 사진이 모두 있는지 계산 전에 확인한다 (모델을 불러오기 전에 빨리 실패)."""
    missing = sorted({name for p in pairs for name in (p["left"], p["right"]) if name not in images})
    if missing:
        raise FileNotFoundError(f"사진 폴더에 없는 사진 {len(missing)}장: {', '.join(missing)}")


# ---------------------------------------------------------------
# 계산과 요약
# ---------------------------------------------------------------
def score_all(pairs, images, score_fn, thresholds, version):
    """쌍마다 점수를 계산하고 판정을 붙인다. score_fn(왼쪽 경로, 오른쪽 경로) → 점수 행."""
    rows = []
    for k, pair in enumerate(pairs, start=1):
        scores = score_fn(images[pair["left"]], images[pair["right"]])
        row = {**pair, **{key: scores[key] for key in SCORE_KEYS}}
        row["verdict"] = ins.judge(row["identity"], row[f"ssim_{version}"], row[f"lpips_sim_{version}"], thresholds)
        rows.append(row)
        print(f"[{k}/{len(pairs)}] {pair['pair_id']}: 신원 {ins.format_score(row['identity'])} · "
              f"SSIM {ins.format_score(row[f'ssim_{version}'])} · 1−LPIPS {ins.format_score(row[f'lpips_sim_{version}'])} "
              f"→ {ins.VERDICT_NAMES[row['verdict']]}", flush=True)
    return rows


def summarize(rows, thresholds, version):
    """비교 유형별 요약. 같은 사람 쌍의 ⚠️가 실험 ①의 '사각지대'와 같은 정의다.

    사각지대 = 신원 ≥ 기준(같은 사람으로 식별) + SSIM과 1−LPIPS 모두 기준 미만(외형 검사 통과)
    """
    out = []
    for pair_type in (WITHIN, CROSS):
        sub = [r for r in rows if r["pair_type"] == pair_type]
        if not sub:
            continue
        counts = Counter(r["verdict"] for r in sub)
        identity_hit = sum(r["identity"] >= thresholds["identity"] for r in sub)  # NaN은 거짓
        appearance_pass = sum(r[f"ssim_{version}"] < thresholds["ssim"] and r[f"lpips_sim_{version}"] < thresholds["lpips_sim"]
                              for r in sub)
        out.append({"유형": TYPE_NAMES[pair_type], "쌍 수": len(sub),
                    "신원 기준 이상": identity_hit, "외형 검사 통과": appearance_pass,
                    **{ins.VERDICT_NAMES[v]: counts.get(v, 0) for v in ins.VERDICT_NAMES}})
    return out


def resolve_out_dir(out, now):
    """결과 폴더 경로를 정한다. 이미 있으면 계산을 시작하기 전에 오류를 낸다 (기존 결과를 덮어쓰지 않음)."""
    out_dir = Path(out) if out else REPO / "results" / f"selfie_identity_{now:%Y%m%d_%H%M%S}"
    if out_dir.exists():
        raise FileExistsError(f"결과 폴더가 이미 있습니다. 다른 폴더를 지정해 주세요: {out_dir}")
    return out_dir


def save(rows, summary, thresholds, version, out_dir, args):
    """점수 표(CSV)와 요약·조건(JSON)을 저장한다. 사진은 저장하지 않는다."""
    out_dir.mkdir(parents=True)
    with (out_dir / "pair_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["pair_id", "pair_type", "condition", "left", "right", *SCORE_KEYS, "verdict"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({**r, "verdict": ins.VERDICT_NAMES[r["verdict"]]} for r in rows)
    from src import face

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode": ins.MODE_NAMES[ins.MODE_PAIR], "image_version": ins.VERSION_NAMES[version],
        "thresholds": thresholds, "n_pairs": len(rows),
        "pairs_source": Path(args.pairs).name if args.pairs else "사진 이름으로 생성 (build_pairs, 팀원 노트북 06과 같은 규칙)",
        "summary": summary, "environment": face.env_info(),
        "note": "통합 검사 도구와 같은 계산. 기준값은 FFHQ·LFW 실험값이며 셀카용으로 검증한 값이 아님. "
                "같은 사진을 여러 쌍에서 반복 사용하므로 49쌍은 독립 표본이 아님 (시연용 기술 결과).",
    }
    # allow_nan=False: NaN이 들어가면 비표준 JSON으로 조용히 저장되지 않고 오류가 난다
    (out_dir / "summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False),
                                          encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", default=None, help="49쌍 목록 JSON (없으면 사진 이름으로 쌍을 만듦)")
    parser.add_argument("--images", required=True, help="사진 22장이 있는 폴더")
    parser.add_argument("--version", choices=list(ins.VERSION_NAMES), default="crop", help="판정에 쓸 이미지 버전 (기본: 얼굴 크롭)")
    parser.add_argument("--out", default=None, help="결과 폴더 (기본: results/selfie_identity_<시각>)")
    args = parser.parse_args()

    try:
        images = index_images(args.images)
        pairs = read_pairs(args.pairs) if args.pairs else build_pairs(images)
        check_inputs(pairs, images)
        out_dir = resolve_out_dir(args.out, datetime.now())  # 모델을 불러오기 전에 확인
    except (OSError, ValueError, KeyError) as err:
        parser.exit(1, f"입력을 확인해 주세요: {err}\n")

    config = ins.load_config()
    thresholds = ins.default_thresholds(config, ins.MODE_PAIR, args.version)
    print(f"{len(pairs)}쌍 · 사진 {len(images)}장 · 한 쌍 비교 · {ins.VERSION_NAMES[args.version]} · 기준값 {thresholds}")

    models = ins.load_models()
    rows = score_all(pairs, images, lambda a, b: ins.score_pair(a, b, models, config["image_size"])[0],
                     thresholds, args.version)
    summary = summarize(rows, thresholds, args.version)
    save(rows, summary, thresholds, args.version, out_dir, args)

    print("\n요약")
    for item in summary:
        print(" ", json.dumps(item, ensure_ascii=False))
    print(f"\n저장: {out_dir}")


if __name__ == "__main__":
    main()
