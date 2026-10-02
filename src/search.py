"""신원 임베딩 검색: 질의 사진마다 검색 대상 중 가장 비슷한 사진 찾기 (설계서 D절·E절).

임베딩은 길이 1로 정규화되어 있으므로 코사인 유사도 = 내적이다.
질의 × 검색 대상 유사도 행렬을 GPU 행렬곱으로 질의 묶음씩 나눠 계산한다.
"""

import time

import numpy as np
from tqdm.auto import tqdm


def nearest(queries, gallery, batch_size=1024, device=None, desc="최근접 검색", topk=1):
    """질의마다 검색 대상 중 최근접(가장 높은 유사도) 사진과, 검색 대상 전체와의 평균 유사도를 구한다.

    - queries: (Q, 512) 정규화된 임베딩
    - gallery: (G, 512) 정규화된 임베딩 (검출 실패 행은 미리 빼고 넣을 것)
    돌려주는 값: dict
      - max_sim : (Q,) 최근접 유사도
      - argmax  : (Q,) 최근접 사진의 번호 (gallery 안에서의 위치)
      - mean_sim: (Q,) 검색 대상 전체와의 평균 유사도 (실험 ③에서 '원본 전체 평균' 판정에 사용)
      - topk_sim, topk_idx: (Q, topk) 유사도 상위 topk장의 점수와 번호 (topk > 1일 때만)
      - seconds : 검색에 걸린 시간 (초)
    """
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    q_all = np.asarray(queries, dtype=np.float32)
    g = torch.from_numpy(np.asarray(gallery, dtype=np.float32)).to(device)
    if np.isnan(q_all).any() or torch.isnan(g).any():
        raise ValueError("임베딩에 NaN이 있음 (검출 실패 행을 빼고 넣어야 함)")
    g_mean = g.mean(dim=0)  # 평균 유사도 = 질의 · (검색 대상 임베딩의 평균)

    max_sim = np.empty(len(q_all), dtype=np.float32)
    argmax = np.empty(len(q_all), dtype=np.int64)
    mean_sim = np.empty(len(q_all), dtype=np.float32)
    if topk > 1:
        topk_sim = np.empty((len(q_all), topk), dtype=np.float32)
        topk_idx = np.empty((len(q_all), topk), dtype=np.int64)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in tqdm(range(0, len(q_all), batch_size), desc=desc):
            q = torch.from_numpy(q_all[s:s + batch_size]).to(device)
            sims = q @ g.T  # (묶음 크기, G)
            best, idx = sims.max(dim=1)
            max_sim[s:s + len(q)] = best.cpu().numpy()
            argmax[s:s + len(q)] = idx.cpu().numpy()
            mean_sim[s:s + len(q)] = (q @ g_mean).cpu().numpy()
            if topk > 1:
                v, ix = sims.topk(topk, dim=1)  # 유사도 높은 순
                topk_sim[s:s + len(q)] = v.cpu().numpy()
                topk_idx[s:s + len(q)] = ix.cpu().numpy()
    if device == "cuda":
        torch.cuda.synchronize()
    out = {"max_sim": max_sim, "argmax": argmax, "mean_sim": mean_sim, "seconds": time.perf_counter() - t0}
    if topk > 1:
        out.update(topk_sim=topk_sim, topk_idx=topk_idx)
    return out
