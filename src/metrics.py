"""유사도 지표: 신원 유사도(코사인), SSIM, 1−LPIPS.

설계서(docs/protocol.md) A절을 따른다.
- 신원 유사도: 임베딩 코사인 유사도
- SSIM: 11×11 가우시안 창, σ=1.5, use_sample_covariance=False, data_range 명시.
        컬러 이미지는 밝기(그레이스케일)로 바꿔 계산
- LPIPS: net="alex", RGB, 입력 범위 [-1, 1]. 유사도로 쓰기 위해 1 − LPIPS
- 전체 이미지 / 정렬된 얼굴 크롭 어느 쪽을 넣어도 동작 (넣는 쪽에서 선택)

모든 지표는 "클수록 비슷함" 방향으로 맞춘다.
"""

import time

import cv2
import numpy as np
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity
from tqdm.auto import tqdm


# ---------------------------------------------------------------
# 이미지 읽기
# ---------------------------------------------------------------
def load_rgb(path):
    """사진을 RGB uint8 배열 (H, W, 3)로 읽는다. 흑백 사진도 3채널로 읽힌다."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"사진을 읽지 못함: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------
# 신원 유사도
# ---------------------------------------------------------------
def cosine(a, b):
    """임베딩 쌍의 코사인 유사도. a, b: (N, D) 또는 (D,). 돌려주는 값: (N,) 또는 실수 하나."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.sum(a * b, axis=-1)


# ---------------------------------------------------------------
# SSIM
# ---------------------------------------------------------------
SSIM_SIGMA = 1.5
SSIM_DATA_RANGE = 1.0  # 그레이스케일 변환 후 값 범위가 0~1


def to_gray(img):
    """이미지를 밝기(그레이스케일) 실수 배열(값 범위 0~1)로 바꾼다.

    - 컬러(RGB): skimage rgb2gray (밝기 가중치 0.2125·R + 0.7154·G + 0.0721·B)
    - 이미 흑백: 0~1 범위로만 바꿈
    """
    img = np.asarray(img)
    if img.ndim == 3:
        return rgb2gray(img)
    if img.dtype == np.uint8:
        return img.astype(np.float64) / 255.0
    return img.astype(np.float64)


def ssim(img1, img2):
    """두 이미지의 SSIM (설계서 A절 설정). 두 이미지는 크기가 같아야 한다.

    skimage 설정의 의미
    - gaussian_weights=True, sigma=1.5: Wang 2004의 11×11 가우시안 창
      (skimage는 창 반지름을 3.5σ로 잡으므로 int(3.5×1.5+0.5)=5 → 11×11)
    - use_sample_covariance=False: Wang 2004 원식과 같은 분산 계산
    - data_range=1.0: 그레이스케일 변환 후 값 범위
    """
    g1, g2 = to_gray(img1), to_gray(img2)
    if g1.shape != g2.shape:
        raise ValueError(f"SSIM은 크기가 같은 이미지끼리만 계산 가능: {g1.shape} vs {g2.shape}")
    return float(structural_similarity(
        g1, g2,
        gaussian_weights=True,
        sigma=SSIM_SIGMA,
        use_sample_covariance=False,
        data_range=SSIM_DATA_RANGE,
    ))


def ssim_pairs(imgs_a, imgs_b, desc="SSIM"):
    """쌍마다 SSIM을 계산. 돌려주는 값: (점수 배열, 쌍당 평균 시간(밀리초))"""
    out = np.empty(len(imgs_a), dtype=np.float64)
    t0 = time.perf_counter()
    for k in tqdm(range(len(imgs_a)), desc=desc):
        out[k] = ssim(imgs_a[k], imgs_b[k])
    ms = 1000 * (time.perf_counter() - t0) / max(len(imgs_a), 1)
    return out, ms


def upper_pairs(n):
    """N장 사진의 모든 쌍 (i < j) 번호. 돌려주는 값: (i 배열, j 배열)"""
    return np.triu_indices(n, k=1)


def fill_symmetric(n, vals):
    """모든 쌍 (i < j)의 값으로 (N, N) 대칭 행렬을 만든다. 대각선(자기 자신)은 1."""
    S = np.eye(n)
    i, j = upper_pairs(n)
    S[i, j] = vals
    S[j, i] = vals
    return S


def ssim_matrix(imgs, desc="SSIM 모든 쌍"):
    """N장 사진의 모든 쌍 SSIM 행렬 (안내서 방식 임계값 계산용). 돌려주는 값: (행렬, 쌍당 시간(밀리초))"""
    i, j = upper_pairs(len(imgs))
    vals, ms = ssim_pairs([imgs[k] for k in i], [imgs[k] for k in j], desc=desc)
    return fill_symmetric(len(imgs), vals), ms


# ---------------------------------------------------------------
# LPIPS (1 − LPIPS 를 유사도로 사용)
# ---------------------------------------------------------------
class LpipsSim:
    """1 − LPIPS 계산기. GPU가 있으면 GPU에서 여러 쌍을 한꺼번에 계산한다.

    사용법:
        scorer = LpipsSim()
        scores, ms_per_pair = scorer(imgs_a, imgs_b)
    imgs_a, imgs_b: RGB uint8 이미지 목록 (흑백 2차원 이미지는 3채널로 복제)
    """

    def __init__(self, device=None):
        import lpips
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()

    def _to_tensor(self, imgs):
        """uint8 이미지 목록 → [-1, 1] 범위 텐서 (N, 3, H, W)."""
        arr = np.stack([np.repeat(im[..., None], 3, axis=2) if im.ndim == 2 else im for im in imgs])
        t = self.torch.from_numpy(arr).permute(0, 3, 1, 2).float()
        return (t / 127.5 - 1.0).to(self.device)

    def __call__(self, imgs_a, imgs_b, batch_size=64, desc="1−LPIPS"):
        n = len(imgs_a)
        out = np.empty(n, dtype=np.float64)
        t0 = time.perf_counter()
        with self.torch.no_grad():
            for s in tqdm(range(0, n, batch_size), desc=desc):
                a, b = imgs_a[s:s + batch_size], imgs_b[s:s + batch_size]
                shapes = {im.shape[:2] for im in list(a) + list(b)}
                if len(shapes) == 1:
                    # 크기가 모두 같으면 한꺼번에 계산
                    d = self.model(self._to_tensor(a), self._to_tensor(b))
                    out[s:s + len(a)] = 1.0 - d.flatten().cpu().numpy()
                else:
                    # 크기가 섞여 있으면 한 쌍씩 계산 (쌍 안의 두 이미지는 크기가 같아야 함)
                    for k in range(len(a)):
                        if a[k].shape[:2] != b[k].shape[:2]:
                            raise ValueError(f"LPIPS는 크기가 같은 이미지끼리만 계산: {a[k].shape} vs {b[k].shape}")
                        d = self.model(self._to_tensor([a[k]]), self._to_tensor([b[k]]))
                        out[s + k] = 1.0 - float(d.item())
            if self.device == "cuda":
                self.torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t0) / max(n, 1)
        return out, ms

    def matrix(self, imgs, batch_size=64, desc="1−LPIPS 모든 쌍"):
        """N장 사진의 모든 쌍 1−LPIPS 행렬. 돌려주는 값: (행렬, 쌍당 시간(밀리초))"""
        i, j = upper_pairs(len(imgs))
        vals, ms = self([imgs[k] for k in i], [imgs[k] for k in j], batch_size=batch_size, desc=desc)
        return fill_symmetric(len(imgs), vals), ms


# ---------------------------------------------------------------
# 크기 맞추기 (실험 ④: 합성 112×112 vs FFHQ 128×128, 설계서 F절)
# ---------------------------------------------------------------
def load_rgb_resized(path, size=112):
    """사진을 RGB로 읽어 size×size로 줄인다 (면적 평균 보간 = 축소에 적합)."""
    img = load_rgb(path)
    if img.shape[:2] == (size, size):
        return img
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------
# LPIPS 모든 쌍을 빠르게: 이미지별 특징을 한 번만 뽑고 행렬 곱으로 계산
# ---------------------------------------------------------------
def lpips_features(scorer, imgs, batch_size=64, desc="LPIPS 특징"):
    """LpipsSim(scorer)으로 이미지마다 LPIPS 층별 정규화 특징을 뽑는다 (모든 쌍 계산용, 크기가 같은 이미지끼리).

    돌려주는 값: 층별 (N, C×H×W) float32 배열 목록
    """
    import lpips

    torch = scorer.torch
    per_layer = None
    with torch.no_grad():
        for s in tqdm(range(0, len(imgs), batch_size), desc=desc):
            x = scorer._to_tensor(imgs[s:s + batch_size])
            outs = scorer.model.net.forward(scorer.model.scaling_layer(x))
            arrs = [lpips.normalize_tensor(o).flatten(1).cpu().numpy().astype(np.float32) for o in outs]
            per_layer = [[a] for a in arrs] if per_layer is None else [p + [a] for p, a in zip(per_layer, arrs)]
    return [np.concatenate(p) for p in per_layer]


def lpips_pairwise(scorer, feats_a, feats_b):
    """lpips_features로 뽑은 두 묶음의 모든 쌍 1−LPIPS 행렬 (N_a, N_b).

    LPIPS = Σ_층 (1/HW) Σ_{c,h,w} w_c · (a − b)²  를 그대로 전개한 정확한 계산:
          = Σ_층 (1/HW) [ Σ w·a² + Σ w·b² − 2 Σ w·a·b ]
    (w: 층별 1×1 합성곱 가중치, a·b: 정규화된 특징. 평가 모드라 드롭아웃은 없음)
    """
    d = np.zeros((feats_a[0].shape[0], feats_b[0].shape[0]), dtype=np.float64)
    for layer, (A, B) in enumerate(zip(feats_a, feats_b)):
        w = scorer.model.lins[layer].model[-1].weight.detach().cpu().numpy().reshape(-1).astype(np.float32)
        hw = A.shape[1] // len(w)
        wv = np.repeat(w, hw)  # 펼친 순서가 (채널, 위치)이므로 채널 가중치를 위치 수만큼 반복
        a2 = (A * A) @ wv
        b2 = (B * B) @ wv
        cross = (A * wv) @ B.T
        d += (a2[:, None].astype(np.float64) + b2[None, :] - 2.0 * cross) / hw
    return 1.0 - d
