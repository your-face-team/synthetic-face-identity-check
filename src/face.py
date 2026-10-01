"""얼굴 검출 → 5점 정렬 → 112×112 크롭 → 신원 임베딩 (insightface buffalo_l).

설계서(docs/protocol.md) A절을 따른다.
- 얼굴인식 모델: insightface buffalo_l (ArcFace, 512차원)
- 검출 실패 시 사진 둘레에 여백(이미지 크기의 25%)을 붙여 한 번 더 시도
- 한 사진에 얼굴이 여럿이면 사진 중앙에 가장 가까운 얼굴 하나만 사용
- 끝내 실패한 사진은 제외 대상으로 표시 (메타 정보의 detected=False)

주의: 이 모듈은 얼굴 이미지를 저장하거나 화면에 띄우지 않는다.
      정렬 크롭은 메모리에서만 쓰고, 다시 필요하면 저장해 둔 5점 좌표로 다시 만든다.
"""

# torch를 가장 먼저 import 해야 onnxruntime이 GPU(CUDA)를 찾을 수 있음 (CLAUDE.md "Colab 환경 메모")
import torch  # noqa: F401

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

PAD_RATIO = 0.25  # 재시도할 때 붙이는 여백 비율 (이미지 가로·세로 크기의 25%)
CROP_SIZE = 112  # 정렬된 얼굴 크롭 크기 (ArcFace 입력 크기)
EMB_DIM = 512  # 신원 임베딩 차원


# ---------------------------------------------------------------
# 모델 불러오기
# ---------------------------------------------------------------
def load_app(det_size=(640, 640)):
    """insightface buffalo_l을 GPU(CUDA)로 불러온다.

    검출(detection), 신원 인식(recognition), 나이·성별 추정(genderage) 모델만 불러온다.
    (나머지 랜드마크 모델은 쓰지 않으므로 속도를 위해 제외)
    """
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition", "genderage"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=det_size)

    providers = app.models["recognition"].session.get_providers()
    if providers[0] == "CUDAExecutionProvider":
        print("얼굴인식 모델: GPU(CUDA)에서 실행")
    else:
        print(f"[경고] 얼굴인식 모델이 GPU가 아닌 {providers[0]}에서 실행됩니다. 처리 시간이 크게 늘어납니다.")
    return app


# ---------------------------------------------------------------
# 검출 보조 함수
# ---------------------------------------------------------------
def pad_image(img, ratio=PAD_RATIO):
    """사진 둘레에 검은 여백을 붙인다. 돌려주는 값: (여백 붙인 사진, 위쪽 여백, 왼쪽 여백)"""
    h, w = img.shape[:2]
    top, left = int(round(h * ratio)), int(round(w * ratio))
    padded = cv2.copyMakeBorder(img, top, top, left, left, cv2.BORDER_CONSTANT, value=0)
    return padded, top, left


def pick_center_face(bboxes, img_shape):
    """검출된 얼굴 상자들 중 사진 중앙에 가장 가까운 것의 번호를 돌려준다."""
    h, w = img_shape[:2]
    cx = (bboxes[:, 0] + bboxes[:, 2]) / 2
    cy = (bboxes[:, 1] + bboxes[:, 3]) / 2
    dist = (cx - w / 2) ** 2 + (cy - h / 2) ** 2
    return int(np.argmin(dist))


def _detect(app, img):
    """얼굴을 검출해 (상자, 5점 좌표, 검출 점수)를 돌려준다. 없으면 None."""
    bboxes, kpss = app.det_model.detect(img, max_num=0, metric="default")
    if bboxes is None or len(bboxes) == 0:
        return None
    i = pick_center_face(bboxes[:, :4], img.shape)
    return bboxes[i, :4].astype(np.float64), kpss[i].astype(np.float64), float(bboxes[i, 4])


def detect_with_retry(app, img):
    """얼굴 검출. 실패하면 여백을 붙여 한 번 더 시도한다.

    돌려주는 값: (상자, 5점 좌표, 검출 점수, 재시도 여부) 또는 None
    좌표는 항상 '원래 사진' 기준으로 돌려준다 (여백만큼 빼서 보정).
    """
    found = _detect(app, img)
    if found is not None:
        return (*found, False)

    padded, top, left = pad_image(img)
    found = _detect(app, padded)
    if found is None:
        return None
    bbox, kps, score = found
    bbox = bbox - np.array([left, top, left, top])
    kps = kps - np.array([left, top])
    return bbox, kps, score, True


def align_crop(img_bgr, kps):
    """5점 좌표로 얼굴을 정렬해 112×112 크롭을 만든다 (BGR).

    insightface 인식 모델이 내부에서 쓰는 것과 같은 정렬 함수를 사용한다.
    좌표가 사진 밖으로 나가는 부분은 검은색으로 채워지므로, 여백을 붙여 검출한 경우와 결과가 같다.
    """
    from insightface.utils import face_align

    return face_align.norm_crop(img_bgr, landmark=kps, image_size=CROP_SIZE)


# ---------------------------------------------------------------
# 여러 장 한꺼번에 처리
# ---------------------------------------------------------------
KPS_COLS = [f"kps_{a}{k}" for k in range(5) for a in ("x", "y")]
BBOX_COLS = ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]


def embed_images(paths, app, root=None, batch_size=128, keep_crops=True, desc="얼굴 임베딩"):
    """여러 장의 사진에서 얼굴을 찾아 신원 임베딩을 만든다.

    매개변수
    - paths: 사진 파일 경로 목록
    - root: 메타 정보에 경로를 이 폴더 기준 상대 경로로 기록 (없으면 전체 경로)
    - batch_size: 신원 임베딩을 한 번에 계산할 얼굴 수 (GPU 효율)
    - keep_crops: 정렬 크롭을 메모리에 남길지 여부 (사진 수가 많으면 메모리를 많이 씀)

    돌려주는 값: (임베딩, 크롭, 메타, 처리시간)
    - 임베딩: (N, 512) float32, 길이 1로 정규화. 검출 실패한 행은 NaN
    - 크롭  : (N, 112, 112, 3) uint8 RGB. 검출 실패한 행은 0. keep_crops=False면 None
    - 메타  : DataFrame (경로, 검출 성공 여부, 재시도 여부, 검출 점수, 추정 나이, 상자·5점 좌표)
    - 처리시간: 단계별 장당 평균 시간(밀리초) dict
    """
    from insightface.app.common import Face

    rec = app.models["recognition"]
    ga = app.models["genderage"]

    n = len(paths)
    emb = np.full((n, EMB_DIM), np.nan, dtype=np.float32)
    crops = np.zeros((n, CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8) if keep_crops else None
    rows = []
    t = {"load": 0.0, "detect": 0.0, "age": 0.0, "embed": 0.0}

    pending_idx, pending_crops = [], []

    def flush():
        """모아 둔 크롭들의 신원 임베딩을 한 번에 계산."""
        if not pending_idx:
            return
        t0 = time.perf_counter()
        feats = rec.get_feat(pending_crops)  # (배치, 512)
        t["embed"] += time.perf_counter() - t0
        feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)  # 길이 1로 정규화
        emb[pending_idx] = feats.astype(np.float32)
        pending_idx.clear()
        pending_crops.clear()

    for i, p in enumerate(tqdm(paths, desc=desc)):
        p = Path(p)
        row = {
            "path": p.relative_to(root).as_posix() if root else str(p),
            "detected": False,
            "retried": False,
            "det_score": np.nan,
            "age": np.nan,
            **{c: np.nan for c in BBOX_COLS + KPS_COLS},
        }

        t0 = time.perf_counter()
        img = cv2.imread(str(p))  # BGR
        t["load"] += time.perf_counter() - t0
        if img is None:
            rows.append(row)  # 파일을 읽지 못함 → 검출 실패로 처리
            continue

        t0 = time.perf_counter()
        found = detect_with_retry(app, img)
        t["detect"] += time.perf_counter() - t0
        if found is None:
            rows.append(row)
            continue

        bbox, kps, score, retried = found
        row.update(detected=True, retried=retried, det_score=score)
        row.update(dict(zip(BBOX_COLS, bbox)))
        row.update(dict(zip(KPS_COLS, kps.ravel())))

        # 나이 추정 (실험 ③에서 아동 제외에 사용)
        t0 = time.perf_counter()
        face = Face(bbox=bbox, kps=kps, det_score=score)
        ga.get(img, face)
        t["age"] += time.perf_counter() - t0
        row["age"] = float(face.age)

        crop = align_crop(img, kps)
        if keep_crops:
            crops[i] = crop[:, :, ::-1]  # BGR → RGB
        pending_idx.append(i)
        pending_crops.append(crop)
        if len(pending_idx) >= batch_size:
            flush()
        rows.append(row)

    flush()
    meta = pd.DataFrame(rows)

    n_ok = int(meta["detected"].sum())
    timing = {
        "n_images": n,
        "n_detected": n_ok,
        "load_ms_per_image": 1000 * t["load"] / max(n, 1),
        "detect_ms_per_image": 1000 * t["detect"] / max(n, 1),  # 재시도 시간 포함
        "age_ms_per_face": 1000 * t["age"] / max(n_ok, 1),
        "embed_ms_per_face": 1000 * t["embed"] / max(n_ok, 1),
        "embed_batch_size": batch_size,
    }
    return emb, crops, meta, timing


def kps_from_meta(meta_row):
    """메타 정보 한 행에서 5점 좌표 (5, 2)를 꺼낸다."""
    return np.array([meta_row[c] for c in KPS_COLS], dtype=np.float64).reshape(5, 2)


def crops_from_meta(paths, meta_rows, desc="얼굴 크롭 다시 만들기"):
    """저장해 둔 5점 좌표로 정렬 크롭을 다시 만든다 (검출을 다시 하지 않음).

    - paths: 사진 파일 경로 목록
    - meta_rows: 같은 순서의 메타 정보 (DataFrame), 모두 detected=True 여야 함
    돌려주는 값: (N, 112, 112, 3) uint8 RGB
    """
    out = np.zeros((len(paths), CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
    for k, (p, (_, row)) in enumerate(tqdm(zip(paths, meta_rows.iterrows()), total=len(paths), desc=desc)):
        if not row["detected"]:
            raise ValueError(f"검출 실패한 사진의 크롭은 만들 수 없음: {p}")
        img = cv2.imread(str(p))
        out[k] = align_crop(img, kps_from_meta(row))[:, :, ::-1]
    return out
