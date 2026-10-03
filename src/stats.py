"""통계 함수: 기준값(FAR), AUC, 부트스트랩 신뢰구간, 안내서 방식 임계값.

설계서(docs/protocol.md) A절·B절을 따른다.
- 모든 무작위 과정은 시드를 고정한다 (기본값 SEED=42)
- 부트스트랩: 1,000회, 백분위수 방식 95% 신뢰구간
"""

import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

SEED = 42
N_BOOT = 1000


# ---------------------------------------------------------------
# 부트스트랩 (공통)
# ---------------------------------------------------------------
def bootstrap_ci(stat_fn, *arrays, n_boot=N_BOOT, seed=SEED, alpha=0.05, desc=None):
    """부트스트랩 95% 신뢰구간.

    같은 길이의 배열들에서 '같은 위치'를 복원 추출로 다시 뽑아 stat_fn을 n_boot번 계산하고,
    그 값들의 2.5%·97.5% 백분위수를 신뢰구간으로 돌려준다.
    stat_fn이 계산할 수 없는 경우(NaN)는 빼고 계산한다.
    """
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    it = range(n_boot) if desc is None else tqdm(range(n_boot), desc=desc)
    for b in it:
        idx = rng.integers(0, n, n)
        vals[b] = stat_fn(*(a[idx] for a in arrays))
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# ---------------------------------------------------------------
# FAR 기준값 (τ_1:1)
# ---------------------------------------------------------------
def far_threshold(impostor_scores, far=1e-4):
    """다른 사람 쌍 점수에서 FAR(타인을 같은 사람으로 잘못 받아들이는 비율)이 far가 되는 기준값.

    정의: k = floor(far × N)개 (최소 1개)일 때, 점수가 k번째로 큰 값을 기준값 τ로 한다.
    → '점수 ≥ τ'인 다른 사람 쌍의 비율이 far 이하가 된다.
      예) N=1,000,000, far=0.0001 → 상위 100번째 값
    """
    x = np.asarray(impostor_scores, dtype=np.float64)
    n = len(x)
    k = max(1, int(np.floor(far * n)))
    return float(np.partition(x, n - k)[n - k])


def far_at(impostor_scores, tau):
    """기준값 tau에서의 실제 FAR (점수 ≥ tau 인 다른 사람 쌍의 비율)."""
    return float(np.mean(np.asarray(impostor_scores) >= tau))


def threshold_ci(impostor_scores, far=1e-4, n_boot=N_BOOT, seed=SEED):
    """기준값 τ의 부트스트랩 95% 신뢰구간 (다른 사람 쌍을 복원 추출)."""
    return bootstrap_ci(lambda x: far_threshold(x, far), impostor_scores,
                        n_boot=n_boot, seed=seed, desc="기준값 신뢰구간")


# ---------------------------------------------------------------
# 비율과 AUC
# ---------------------------------------------------------------
def rate_ci(flags, n_boot=N_BOOT, seed=SEED):
    """참/거짓 배열의 비율과 부트스트랩 95% 신뢰구간. 돌려주는 값: (비율, 하한, 상한)"""
    flags = np.asarray(flags, dtype=np.float64)
    lo, hi = bootstrap_ci(np.mean, flags, n_boot=n_boot, seed=seed)
    return float(flags.mean()), lo, hi


def auc(scores, labels):
    """AUC: 점수가 클수록 '같은 사람(label=1)'일 것이라는 판별의 정확도 (0.5=무작위, 1=완벽)."""
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return np.nan  # 한쪽 집단만 있으면 계산 불가
    return float(roc_auc_score(labels, scores))


def auc_ci(scores, labels, n_boot=N_BOOT, seed=SEED):
    """AUC와 부트스트랩 95% 신뢰구간 (쌍을 복원 추출). 돌려주는 값: (AUC, 하한, 상한)"""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    lo, hi = bootstrap_ci(auc, scores, labels, n_boot=n_boot, seed=seed)
    return auc(scores, labels), lo, hi


# ---------------------------------------------------------------
# 다른 사람 쌍 무작위 추출
# ---------------------------------------------------------------
def sample_impostor_pairs(person_ids, valid_idx, n_pairs, seed=SEED):
    """서로 다른 사람의 사진 쌍을 중복 없이 n_pairs개 무작위로 뽑는다.

    - person_ids: 사진마다의 인물 이름(또는 번호) 배열
    - valid_idx: 뽑을 수 있는 사진 번호 (예: 얼굴 검출에 성공한 사진만)
    돌려주는 값: (i 배열, j 배열) — i < j, 같은 쌍이 두 번 나오지 않음
    """
    person_ids = np.asarray(person_ids)
    valid_idx = np.asarray(valid_idx)
    n_total = len(person_ids)

    # 뽑을 수 있는 다른 사람 쌍의 총수보다 많이 요청하면 끝나지 않으므로 미리 확인
    _, counts = np.unique(person_ids[valid_idx], return_counts=True)
    n_possible = (len(valid_idx) ** 2 - np.sum(counts.astype(np.int64) ** 2)) // 2
    if n_pairs > n_possible:
        raise ValueError(f"요청한 쌍 수({n_pairs:,})가 가능한 다른 사람 쌍 수({n_possible:,})보다 많음")

    rng = np.random.default_rng(seed)
    keys = np.empty(0, dtype=np.int64)
    while len(keys) < n_pairs:
        m = int((n_pairs - len(keys)) * 1.2) + 1000  # 같은 사람·중복으로 버려질 몫까지 넉넉히 뽑음
        i = rng.choice(valid_idx, m)
        j = rng.choice(valid_idx, m)
        diff = person_ids[i] != person_ids[j]  # 같은 사람 쌍 제외 (같은 사진끼리도 여기서 빠짐)
        a = np.minimum(i, j)[diff].astype(np.int64)
        b = np.maximum(i, j)[diff].astype(np.int64)
        keys = np.concatenate([keys, a * n_total + b])
        # 중복 쌍 제거 (뽑힌 순서는 유지 → 앞에서부터 자르면 무작위성 유지)
        _, first = np.unique(keys, return_index=True)
        keys = keys[np.sort(first)]
    keys = keys[:n_pairs]
    return keys // n_total, keys % n_total


# ---------------------------------------------------------------
# 안내서 방식 임계값 (실험 ①, ④에서 사용)
# ---------------------------------------------------------------
def guide_threshold(sim_matrix, groups=None, n_splits=100, q=0.99, seed=SEED, return_values=False):
    """안내서 방식 임계값 (안내서 p.97, 설계서 A절·C절).

    원본 N장을 50:50으로 나누고, 두 그룹 사이 '모든 쌍'의 유사도를 구한다.
    이를 n_splits번 반복해 나온 값을 모두 모은 뒤 q분위수(기본 99%)를 임계값으로 한다.
    ("모든 쌍을 모은다"는 설계서에 명시한 우리 해석)

    - sim_matrix: (N, N) 대칭 유사도 행렬 (클수록 비슷함). 쌍마다 한 번만 계산해 두고
      분할마다 필요한 부분만 꺼내 쓰므로 계산이 빠르다.
    - groups: 사진마다의 사람 이름(또는 번호).
        · 주면 '사람 단위 분할': 사람들을 50:50으로 나눠 두 그룹에 같은 사람이 없게 함
          (→ 다른 사람끼리의 유사도만 모임. 실험 ①의 주 결과)
        · None이면 '사진 단위 무작위 분할' (실험 ①의 민감도 확인)
      그룹(또는 사진) 수가 홀수면 한쪽이 하나 더 많다.
    - return_values=True면 (임계값, 모은 값 배열)을 돌려준다.
    """
    S = np.asarray(sim_matrix, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f"정사각 유사도 행렬이 필요함: {S.shape}")
    n = S.shape[0]
    rng = np.random.default_rng(seed)
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != n:
            raise ValueError(f"groups 길이({len(groups)})가 행렬 크기({n})와 다름")
        uniq = np.unique(groups)
        if len(uniq) < 2:
            raise ValueError("사람 단위 분할에는 2명 이상이 필요함")
    values = []
    for _ in range(n_splits):
        if groups is None:
            perm = rng.permutation(n)
            a, b = perm[: n // 2], perm[n // 2:]
        else:
            g = rng.permutation(uniq)
            in_a = np.isin(groups, g[: len(g) // 2])
            a, b = np.where(in_a)[0], np.where(~in_a)[0]
        values.append(S[np.ix_(a, b)].ravel())
    values = np.concatenate(values)
    thr = float(np.quantile(values, q))
    return (thr, values) if return_values else thr


# ---------------------------------------------------------------
# 건수가 적은 비율의 정확한 신뢰구간
# ---------------------------------------------------------------
def clopper_pearson(k, n, alpha=0.05):
    """n건 중 k건일 때 비율의 정확한(Clopper-Pearson) 95% 신뢰구간. 돌려주는 값: (하한, 상한)

    0건이나 전부일 때 부트스트랩 구간은 [0, 0]처럼 폭이 0으로 무너지므로, 건수가 적은 점검 묶음에는 이 구간을 쓴다.
    예) 40건 중 0건 → (0, 0.088): '유출이 없다'가 아니라 '있어도 8.8% 이하일 가능성이 높다'는 뜻
    """
    from scipy.stats import beta

    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def guide_threshold_ci(sim_matrix, n_boot=N_BOOT, n_splits=100, q=0.99, seed=SEED, desc="안내서 기준값 신뢰구간"):
    """안내서 방식 임계값(guide_threshold, 사진 단위 분할)의 부트스트랩 95% 신뢰구간 (설계서 F절).

    원본 사진을 복원 추출로 다시 뽑아 같은 방식(50:50 × n_splits회, 모든 쌍의 q분위수)으로 다시 계산한다.
    같은 사진이 두 번 뽑혀 생기는 '자기 자신과의 쌍'은 제외한다.
    돌려주는 값: (하한, 상한)
    """
    S = np.asarray(sim_matrix, dtype=np.float64)
    n = S.shape[0]
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in tqdm(range(n_boot), desc=desc):
        idx = rng.integers(0, n, n)
        Sb = S[np.ix_(idx, idx)]
        pooled = []
        for _ in range(n_splits):
            perm = rng.permutation(n)
            a, c = perm[: n // 2], perm[n // 2:]
            block = Sb[np.ix_(a, c)]
            same = idx[a][:, None] == idx[c][None, :]
            pooled.append(block[~same])
        vals[b] = np.quantile(np.concatenate(pooled), q)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
