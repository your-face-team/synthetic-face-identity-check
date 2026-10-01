"""사각지대 판정과 조건별 결과 표 (설계서 C절).

용어
- 신원 탐지: 신원 유사도 ≥ τ_1:1 (같은 사람으로 식별됨)
- SSIM 통과 / LPIPS 통과: 점수가 안내서 임계값 '미만' (안내서 방식 검사에서 "원본과 너무 비슷하다"로 걸리지 않음)
- 사각지대: 같은 사람 쌍 중 신원 탐지 + SSIM 통과 + LPIPS 통과
  (= 같은 사람으로 식별되지만 외형 지표 검사는 모두 통과)
- 역전 비율: 같은 사람 쌍(조건 변경)의 점수가 같은 조건 다른 사람 쌍 점수의 중앙값보다 낮은 비율
"""

import numpy as np
import pandas as pd

from src import stats


def metric_cols(version):
    """버전(full=전체 이미지, crop=얼굴 크롭)에 맞는 열 이름."""
    return {"identity": "identity", "ssim": f"ssim_{version}", "lpips": f"lpips_sim_{version}"}


def judge(pairs, tau, thr, version):
    """쌍마다 판정 결과를 붙인 표를 돌려준다.

    - thr: 안내서 임계값 dict (키: 'ssim_full', 'lpips_sim_full', 'ssim_crop', 'lpips_sim_crop')
    추가되는 열: id_hit, ssim_pass, lpips_pass, blind (참/거짓)
    """
    c = metric_cols(version)
    out = pairs.copy()
    out["id_hit"] = out[c["identity"]] >= tau
    out["ssim_pass"] = out[c["ssim"]] < thr[c["ssim"]]
    out["lpips_pass"] = out[c["lpips"]] < thr[c["lpips"]]
    out["blind"] = out["id_hit"] & out["ssim_pass"] & out["lpips_pass"]
    return out


def reversal_flags(same, diff, col):
    """같은 사람 쌍마다 '같은 조건 다른 사람 쌍 중앙값보다 낮은가'를 참/거짓으로."""
    if len(diff) == 0:
        return np.full(len(same), np.nan)
    return (same[col] < np.median(diff[col])).to_numpy(dtype=float)


def condition_table(pairs, tau, thr, version, seed=stats.SEED):
    """조건별 결과 표 (마지막 행은 '전체').

    pairs: build_pairs 결과에 점수 열(identity, ssim_*, lpips_sim_*)이 붙은 표 (검출 실패 쌍은 미리 제외)
    """
    c = metric_cols(version)
    j = judge(pairs, tau, thr, version)
    order = list(dict.fromkeys(j["condition"]))  # 처음 나온 순서 유지
    rows, all_same, all_rev = [], [], {k: [] for k in c}

    def make_row(label, same, diff, rev):
        r = {"조건": label, "같은 사람 쌍 수": len(same)}
        if len(same):
            r["신원 탐지율"] = same["id_hit"].mean()
            r["SSIM 통과율"] = same["ssim_pass"].mean()
            r["LPIPS 통과율"] = same["lpips_pass"].mean()
            rate, lo, hi = stats.rate_ci(same["blind"].to_numpy(), seed=seed)
            r.update({"사각지대 비율": rate, "사각지대 CI 하한": lo, "사각지대 CI 상한": hi})
            r.update({"역전 비율(신원)": np.nanmean(rev["identity"]),
                      "역전 비율(SSIM)": np.nanmean(rev["ssim"]),
                      "역전 비율(LPIPS)": np.nanmean(rev["lpips"])})
            r.update({"평균 신원 유사도": same[c["identity"]].mean(),
                      "평균 SSIM": same[c["ssim"]].mean(),
                      "평균 1−LPIPS": same[c["lpips"]].mean()})
        r["다른 사람 쌍 수"] = len(diff)
        if len(diff):
            r["다른 사람 신원 오인 수"] = int(diff["id_hit"].sum())
            r["다른 사람 SSIM 초과 비율"] = float((~diff["ssim_pass"]).mean())
            r["다른 사람 LPIPS 초과 비율"] = float((~diff["lpips_pass"]).mean())
        return r

    for cond in order:
        sub = j[j["condition"] == cond]
        same, diff = sub[sub["same"]], sub[~sub["same"]]
        rev = {k: reversal_flags(same, diff, col) for k, col in c.items()}
        rows.append(make_row(sub["label"].iloc[0], same, diff, rev))
        all_same.append(same)
        for k in c:
            all_rev[k].append(rev[k])

    same_all = pd.concat(all_same)
    diff_all = j[~j["same"]]
    rev_all = {k: np.concatenate(v) for k, v in all_rev.items()}
    rows.append(make_row("전체", same_all, diff_all, rev_all))
    return pd.DataFrame(rows)


def overall_blind_rate(pairs, tau, thr, version, seed=stats.SEED):
    """같은 사람 쌍 전체의 사각지대 비율과 95% CI (민감도 확인 요약용). 돌려주는 값: (비율, 하한, 상한, n)"""
    j = judge(pairs[pairs["same"]], tau, thr, version)
    rate, lo, hi = stats.rate_ci(j["blind"].to_numpy(), seed=seed)
    return rate, lo, hi, len(j)
