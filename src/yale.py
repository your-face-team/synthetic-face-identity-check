"""Yale Face / Extended Yale B: 파일 이름 해석, 조건 정의, 쌍 구성 (설계서 C절).

조건(condition) 하나는 다음으로 정의한다.
- base_key: 기준 사진 열쇠 (예: Yale 'normal', Yale B 'P00A+000E+00')
- keys    : 변형 사진 열쇠 목록 (Yale은 1개, Yale B 조명 Subset은 조명 위치 여러 개)

쌍 구성
- 같은 사람 쌍: 사람마다 기준 사진 ↔ 각 변형 사진
- 다른 사람 쌍: 변형 열쇠마다, 그 사진을 가진 사람들끼리 모든 조합 (= 같은 조건끼리)
"""

import math
import re
from itertools import combinations

import numpy as np
import pandas as pd

from src import data_utils as du

# ---------------------------------------------------------------
# Yale Face
# ---------------------------------------------------------------
# 설계서 C절 순서. 안경 조건만 기준이 noglasses, 나머지는 normal
YALE_CONDITIONS = ["glasses", "happy", "sad", "sleepy", "surprised", "wink", "leftlight", "rightlight", "centerlight"]
YALE_BASE = {"glasses": "noglasses"}
YALE_DEFAULT_BASE = "normal"


def parse_yale(images_dir):
    """Yale 이미지 폴더(PNG 변환본)를 읽어 사진 목록 표를 만든다.

    파일 이름 예: subject01.happy.png → person='subject01', key='happy'
    돌려주는 값: (표[path, person, key], 해석하지 못한 파일 이름 목록)
    """
    rows, skipped = [], []
    for p in du.list_images(images_dir):
        m = re.fullmatch(r"(subject\d+)\.([a-z]+)", p.stem, re.I)
        if not m:
            skipped.append(p.name)
            continue
        rows.append({"path": p, "person": m.group(1).lower(), "key": m.group(2).lower()})
    df = pd.DataFrame(rows).drop_duplicates(["person", "key"]).reset_index(drop=True)
    return df, skipped


def yale_conditions():
    """Yale 조건 목록: [{'condition', 'label', 'base_key', 'keys'}]"""
    return [
        {"condition": c, "label": c, "base_key": YALE_BASE.get(c, YALE_DEFAULT_BASE), "keys": [c]}
        for c in YALE_CONDITIONS
    ]


# ---------------------------------------------------------------
# Extended Yale B
# ---------------------------------------------------------------
YALEB_BASE = "P00A+000E+00"
YALEB_RE = re.compile(r"(yaleB\d+)_(P(\d{2})A([+-]\d{3})E([+-]\d{2}))", re.I)
# 표준 조명 Subset 경계 (θ를 반올림한 정수 기준 상한)
SUBSET_UPPER = [(1, 12), (2, 25), (3, 50), (4, 77)]
SUBSET_RANGE = {1: "0~12°", 2: "13~25°", 3: "26~50°", 4: "51~77°", 5: "78° 이상"}
# 문헌 표준 분류에 맞추기 위한 예외 (설계서 C절, I절 변경 기록)
# A±035E+40은 공식으로 θ=51.1°지만, 문헌의 표준 Subset 구성(위치 수 7·12·12·14·19)은 이 두 위치를 Subset3에 넣는다.
SUBSET_OVERRIDE = {(35, 40): 3, (-35, 40): 3}
# 기준 사진(A+000E+00)을 Subset1에서 뺀 뒤의 표준 위치 수
STANDARD_SUBSET_COUNTS = {1: 6, 2: 12, 3: 12, 4: 14, 5: 19}


def lighting_theta(azimuth, elevation):
    """조명 방향과 카메라 축 사이 각도 θ (도). θ = arccos(cos A · cos E)"""
    c = math.cos(math.radians(azimuth)) * math.cos(math.radians(elevation))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def lighting_subset(theta):
    """θ(도)를 정수로 반올림해 표준 Subset 1~5로 구분."""
    t = round(theta)
    for s, upper in SUBSET_UPPER:
        if t <= upper:
            return s
    return 5


def subset_of(azimuth, elevation):
    """조명 위치(A, E)의 Subset. 공식(θ 반올림 후 구간) + 문헌 표준 분류 예외(SUBSET_OVERRIDE)."""
    if (azimuth, elevation) in SUBSET_OVERRIDE:
        return SUBSET_OVERRIDE[(azimuth, elevation)]
    return lighting_subset(lighting_theta(azimuth, elevation))


def parse_yaleb(root):
    """Yale B 폴더를 읽어 사진 목록 표를 만든다 (Ambient 사진 제외).

    파일 이름 예: yaleB11_P00A+010E-20.pgm → person='yaleb11', key='P00A+010E-20', pose=0, A=10, E=-20
    돌려주는 값: (표[path, person, key, pose, A, E, theta, subset], 해석하지 못한(또는 Ambient) 파일 이름 목록)
    """
    rows, skipped = [], []
    for p in du.list_images(root):
        m = YALEB_RE.search(p.name)
        if not m or "ambient" in p.name.lower():
            skipped.append(p.name)
            continue
        a, e = int(m.group(4)), int(m.group(5))
        theta = lighting_theta(a, e)
        rows.append({
            "path": p, "person": m.group(1).lower(), "key": m.group(2).upper(),
            "pose": int(m.group(3)), "A": a, "E": e, "theta": theta, "subset": subset_of(a, e),
        })
    df = pd.DataFrame(rows).drop_duplicates(["person", "key"]).reset_index(drop=True)
    return df, skipped


def yaleb_conditions(df):
    """Yale B 조건 목록: 각도 P01~P08 (정면 조명) + 정면 각도(P00)의 조명 Subset1~5."""
    conds = []
    for k in range(1, 9):
        key = f"P{k:02d}A+000E+00"
        conds.append({"condition": f"pose_P{k:02d}", "label": f"각도 P{k:02d}", "base_key": YALEB_BASE, "keys": [key]})
    p00 = df[(df["pose"] == 0) & (df["key"] != YALEB_BASE)]
    for s in range(1, 6):
        keys = sorted(p00.loc[p00["subset"] == s, "key"].unique())
        conds.append({"condition": f"light_S{s}", "label": f"조명 Subset{s} ({SUBSET_RANGE[s]})",
                      "base_key": YALEB_BASE, "keys": keys})
    return conds


def yaleb_experiment_images(df):
    """실험에 쓰는 Yale B 사진만 고른다: 정면 각도(P00) 전체 + 각도 P01~P08의 정면 조명 사진."""
    keep = (df["pose"] == 0) | ((df["pose"] >= 1) & (df["pose"] <= 8) & (df["A"] == 0) & (df["E"] == 0))
    return df[keep].reset_index(drop=True)


# ---------------------------------------------------------------
# 쌍 구성 (두 데이터셋 공통)
# ---------------------------------------------------------------
def build_pairs(df, conditions):
    """조건 목록에 따라 같은 사람 쌍과 다른 사람 쌍을 만든다.

    - df: 사진 목록 표 (person, key 열 필요). 표의 행 번호가 사진 번호(idx)가 된다.
    - 실행 시 사람별로 기준·변형 사진이 있는지 확인하고, 없는 조합은 빼고 그 수를 기록한다.

    돌려주는 값: (쌍 표, 조건별 누락 표)
    - 쌍 표 열: condition, label, base_key, key, same, person1, person2, idx1, idx2
    - 누락 표 열: condition, label, persons, missing_base, missing_variant (사람 수 기준 없는 조합 수)
    """
    lookup = {(r.person, r.key): i for i, r in enumerate(df.itertuples())}
    persons = sorted(df["person"].unique())
    pairs, missing = [], []
    for c in conditions:
        miss_base = miss_var = 0
        for p in persons:
            a = lookup.get((p, c["base_key"]))
            if a is None:
                miss_base += 1
                continue
            for key in c["keys"]:
                b = lookup.get((p, key))
                if b is None:
                    miss_var += 1
                    continue
                pairs.append({"condition": c["condition"], "label": c["label"], "base_key": c["base_key"],
                              "key": key, "same": True, "person1": p, "person2": p, "idx1": a, "idx2": b})
        for key in c["keys"]:
            have = [p for p in persons if (p, key) in lookup]
            for p1, p2 in combinations(have, 2):
                pairs.append({"condition": c["condition"], "label": c["label"], "base_key": c["base_key"],
                              "key": key, "same": False, "person1": p1, "person2": p2,
                              "idx1": lookup[(p1, key)], "idx2": lookup[(p2, key)]})
        missing.append({"condition": c["condition"], "label": c["label"], "persons": len(persons),
                        "n_keys": len(c["keys"]), "missing_base": miss_base, "missing_variant": miss_var})
    pair_df = pd.DataFrame(pairs)
    pair_df["idx1"] = pair_df["idx1"].astype(int)
    pair_df["idx2"] = pair_df["idx2"].astype(int)
    return pair_df, pd.DataFrame(missing)
