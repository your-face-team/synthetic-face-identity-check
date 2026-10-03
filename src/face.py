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
# CUDA 실행 설정
# cudnn_conv_algo_search="DEFAULT": cuDNN이 합성곱 알고리즘을 '탐색'하지 않고 기본값을 쓰게 함.
# Colab CUDA 13 + onnxruntime-gpu 1.30에서 탐색(기본 설정)을 하면 인식 모델의 일부 층(Conv_19)이
# "CUDNN_FE failure 8: HEURISTIC_QUERY_FAILED" 오류로 CPU로 몰래 넘어가는 문제가 있었음 (2026-10-02 확인)
CUDA_OPTIONS = {"cudnn_conv_algo_search": "DEFAULT"}
PROVIDERS = [("CUDAExecutionProvider", CUDA_OPTIONS), "CPUExecutionProvider"]
DEFAULT_MODULES = ["detection", "recognition", "genderage"]


# 이번 실행에서 얼굴인식 모델을 어느 장치로 불러왔는지 ("GPU" / "CPU"). load_app이 정함
RUN_DEVICE = None


def env_info():
    """임베딩을 만든 실행 환경 정보 (임베딩 메타 json에 함께 기록해 나중에 비교할 수 있게)."""
    import os
    import platform

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        # 실제 실행 장치: CPU에서 잰 처리 시간은 GPU 시간과 비교할 수 없으므로 반드시 기록
        "execution_device": RUN_DEVICE or ("GPU" if torch.cuda.is_available() else "CPU"),
        "cpu_threads": os.cpu_count(),
        "cuda_provider_options": CUDA_OPTIONS,
    }
    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__
    except ImportError:
        info["onnxruntime"] = None
    return info


def model_providers(app):
    """불러온 모델마다 실제로 쓰는 실행기 목록. 예: {'detection': 'CUDAExecutionProvider', ...}"""
    return {name: m.session.get_providers()[0] for name, m in app.models.items()}


def load_app(det_size=(640, 640), allowed_modules=DEFAULT_MODULES, require_gpu=True, allow_cpu=False):
    """insightface buffalo_l을 불러오고, 실제로 어느 장치에서 도는지 확인한다.

    - allowed_modules: 불러올 모델. 기본은 검출·신원 인식·나이 추정 3개 (None이면 5개 전부)
    - GPU가 있으면: CUDA로 불러오고, 시험 추론 '후' 모든 모델이 CUDA인지 확인한다.
      (준비 직후에는 CUDA로 보여도 첫 추론에서 cuDNN 오류가 나면 CPU로 '몰래' 넘어갈 수 있음)
      require_gpu=True면 하나라도 CUDA가 아닐 때 오류로 멈춘다.
    - GPU가 없으면: allow_cpu=True일 때만 CPU로 실행한다 (CPU 스레드 = os.cpu_count()). 아니면 오류로 멈춘다.
      (Colab GPU 사용량 한도 등으로 GPU를 못 쓸 때를 위한 'CPU 모드', 설계서 I절)
    - 시험 추론에는 insightface 내장 테스트 사진(t1)을 쓰며, 메모리에서만 쓰고 저장·표시하지 않는다.
    """
    global RUN_DEVICE
    import os

    from insightface.app import FaceAnalysis
    from insightface.data import get_image

    if torch.cuda.is_available():
        app = FaceAnalysis(name="buffalo_l", allowed_modules=allowed_modules, providers=PROVIDERS)
        app.prepare(ctx_id=0, det_size=det_size)
        RUN_DEVICE = "GPU"
    else:
        if not allow_cpu:
            raise RuntimeError("GPU를 찾을 수 없습니다. 런타임 유형(T4 GPU)을 확인하거나, CPU로 진행하려면 allow_cpu=True로 불러오세요.")
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = os.cpu_count() or 1  # CPU 코어를 모두 사용 (속도)
        app = FaceAnalysis(name="buffalo_l", allowed_modules=allowed_modules,
                           providers=["CPUExecutionProvider"], sess_options=opts)
        app.prepare(ctx_id=-1, det_size=det_size)  # ctx_id=-1: CPU
        RUN_DEVICE = "CPU"
        print(f"[경고] GPU 없음 → CPU 모드로 실행합니다 (CPU 스레드 {opts.intra_op_num_threads}개). "
              "처리 시간이 GPU보다 훨씬 길고, 측정한 시간은 GPU 시간과 비교할 수 없습니다.")

    n_faces = len(app.get(get_image("t1")))  # 시험 추론 (모든 모델이 한 번씩 실행됨)
    providers = model_providers(app)
    if RUN_DEVICE == "CPU":
        print(f"얼굴인식 모델 {len(providers)}개 CPU에서 실행 확인 (시험 추론 얼굴 {n_faces}개)")
        return app
    not_gpu = {k: v for k, v in providers.items() if v != "CUDAExecutionProvider"}
    if not_gpu and require_gpu:
        raise RuntimeError(
            f"GPU가 아닌 실행기로 넘어간 모델이 있습니다: {not_gpu}. "
            "setup_colab.sh를 다시 실행하고, 그래도 같으면 src/check_env.py 출력을 알려주세요.")
    if not_gpu:
        print(f"[경고] GPU가 아닌 실행기로 넘어간 모델: {not_gpu}")
    else:
        print(f"얼굴인식 모델 {len(providers)}개 모두 GPU(CUDA)에서 실행 확인 (시험 추론 얼굴 {n_faces}개)")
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


def embed_images(paths, app, root=None, batch_size=128, keep_crops=True, desc="얼굴 임베딩", aligned_fallback=False):
    """여러 장의 사진에서 얼굴을 찾아 신원 임베딩을 만든다.

    매개변수
    - paths: 사진 파일 경로 목록
    - root: 메타 정보에 경로를 이 폴더 기준 상대 경로로 기록 (없으면 전체 경로)
    - batch_size: 신원 임베딩을 한 번에 계산할 얼굴 수 (GPU 효율)
    - keep_crops: 정렬 크롭을 메모리에 남길지 여부 (사진 수가 많으면 메모리를 많이 씀)
    - aligned_fallback: True면, 검출에 끝내 실패했지만 이미 112×112로 정렬된 사진은
      사진을 그대로 정렬 크롭으로 써서 임베딩한다 (설계서 E절, IDiff-Face 합성 이미지용).
      이 경우 detected=False, aligned_fallback=True로 표시하고 나이는 추정하지 않는다.

    돌려주는 값: (임베딩, 크롭, 메타, 처리시간)
    - 임베딩: (N, 512) float32, 길이 1로 정규화. 검출 실패한 행은 NaN (대체 사용 행 제외)
    - 크롭  : (N, 112, 112, 3) uint8 RGB. 검출 실패한 행은 0. keep_crops=False면 None
    - 메타  : DataFrame (경로, 검출 성공 여부, 재시도 여부, 대체 사용 여부, 검출 점수, 추정 나이, 상자·5점 좌표)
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
            "aligned_fallback": False,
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
            if aligned_fallback and img.shape[:2] == (CROP_SIZE, CROP_SIZE):
                # 이미 정렬된 112×112 사진: 사진 그대로를 정렬 크롭으로 사용해 임베딩만 계산
                row["aligned_fallback"] = True
                if keep_crops:
                    crops[i] = img[:, :, ::-1]
                pending_idx.append(i)
                pending_crops.append(img)
                if len(pending_idx) >= batch_size:
                    flush()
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
    n_fallback = int(meta["aligned_fallback"].sum())
    timing = {
        "n_images": n,
        "n_detected": n_ok,
        "n_aligned_fallback": n_fallback,
        "load_ms_per_image": 1000 * t["load"] / max(n, 1),
        "detect_ms_per_image": 1000 * t["detect"] / max(n, 1),  # 재시도 시간 포함
        "age_ms_per_face": 1000 * t["age"] / max(n_ok, 1),
        "embed_ms_per_face": 1000 * t["embed"] / max(n_ok + n_fallback, 1),
        "embed_batch_size": batch_size,
        "environment": env_info(),  # 어떤 환경에서 만든 임베딩인지 기록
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


# ---------------------------------------------------------------
# 사진이 많을 때: 나눠서 처리하고 중간 저장 (세션이 끊겨도 이어서)
# ---------------------------------------------------------------
def _merge_timing(parts):
    """부분별 처리 시간을 사진 수로 가중 평균해 하나로 합친다."""
    n_img = sum(t["n_images"] for t in parts)
    n_det = sum(t["n_detected"] for t in parts)
    merged = {"n_images": n_img, "n_detected": n_det, "embed_batch_size": parts[0]["embed_batch_size"],
              "n_aligned_fallback": sum(t.get("n_aligned_fallback", 0) for t in parts)}
    # 부분마다 실행 환경이 다를 수 있으므로(세션이 바뀌며 이어서 계산한 경우) 서로 다른 환경을 모두 기록
    envs = []
    for t in parts:
        e = t.get("environment")
        if e not in envs:
            envs.append(e)
    merged["environment"] = envs[0] if len(envs) == 1 else envs
    for k in ("load_ms_per_image", "detect_ms_per_image"):
        merged[k] = sum(t[k] * t["n_images"] for t in parts) / max(n_img, 1)
    merged["age_ms_per_face"] = sum(t["age_ms_per_face"] * t["n_detected"] for t in parts) / max(n_det, 1)
    n_emb = [t["n_detected"] + t.get("n_aligned_fallback", 0) for t in parts]
    merged["embed_ms_per_face"] = sum(t["embed_ms_per_face"] * k for t, k in zip(parts, n_emb)) / max(sum(n_emb), 1)
    return merged


def embed_in_chunks(paths, app_loader, root, save_dir, prefix, chunk_size=10_000, batch_size=128, desc="임베딩",
                    **embed_kwargs):
    """사진을 chunk_size장씩 나눠 임베딩하고, 부분마다 save_dir에 저장한다.

    - 이미 끝난 부분은 건너뛰므로, 세션이 끊겨도 다시 실행하면 이어서 진행된다.
    - 모든 부분이 끝나면 하나로 합쳐 <prefix>_emb.npy, <prefix>_meta.csv, <prefix>_timing.json을 만들고
      부분 파일은 지운다. 최종 파일이 이미 있고 사진 목록이 같으면 불러오기만 한다.
    - app_loader: 얼굴인식 모델을 불러오는 함수 (계산할 부분이 있을 때만 한 번 호출)
    - embed_kwargs: embed_images에 그대로 넘길 추가 옵션 (예: aligned_fallback=True)

    돌려주는 값: (임베딩, 메타, 처리시간, 불러왔는지 여부)
    """
    import json
    import math

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    rel = [Path(p).relative_to(root).as_posix() for p in paths]
    emb_file = save_dir / f"{prefix}_emb.npy"
    meta_file = save_dir / f"{prefix}_meta.csv"
    timing_file = save_dir / f"{prefix}_timing.json"

    # 1) 최종 파일이 이미 있으면 불러오기
    if emb_file.exists() and meta_file.exists() and timing_file.exists():
        emb = np.load(emb_file)
        meta = pd.read_csv(meta_file)
        if meta["path"].tolist() == rel and emb.shape == (len(rel), EMB_DIM):
            print(f"Drive에 저장된 임베딩을 불러왔습니다: {emb_file.name} (계산 건너뜀)")
            return emb, meta, json.loads(timing_file.read_text(encoding="utf-8")), True
        print("저장된 임베딩이 지금 사진 목록과 달라 다시 계산합니다.")

    # 2) 부분별 계산 (끝난 부분은 건너뜀)
    n_chunks = math.ceil(len(paths) / chunk_size)
    app = None
    part_files = []
    for c in range(n_chunks):
        s, e = c * chunk_size, min((c + 1) * chunk_size, len(paths))
        stem = save_dir / f"{prefix}_part{c + 1:02d}of{n_chunks:02d}"
        f_emb, f_meta, f_time = (Path(f"{stem}_emb.npy"), Path(f"{stem}_meta.csv"), Path(f"{stem}_timing.json"))
        part_files.append((f_emb, f_meta, f_time))
        if f_time.exists() and f_emb.exists() and f_meta.exists():  # timing 파일은 마지막에 쓰므로 '완료 표시' 역할
            if pd.read_csv(f_meta)["path"].tolist() == rel[s:e]:
                print(f"부분 {c + 1}/{n_chunks} ({s:,}~{e - 1:,}번) 이미 완료 → 건너뜀")
                continue
        if app is None:
            app = app_loader()
        emb, _, meta, timing = embed_images(paths[s:e], app, root=root, batch_size=batch_size,
                                            keep_crops=False, desc=f"{desc} {c + 1}/{n_chunks}", **embed_kwargs)
        np.save(f_emb, emb)
        meta.to_csv(f_meta, index=False)
        f_time.write_text(json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"부분 {c + 1}/{n_chunks} 저장 완료 ({f_emb.name})")

    # 3) 합치기 → 최종 파일 저장 → 부분 파일 삭제
    emb = np.concatenate([np.load(f[0]) for f in part_files])
    meta = pd.concat([pd.read_csv(f[1]) for f in part_files], ignore_index=True)
    timing = _merge_timing([json.loads(f[2].read_text(encoding="utf-8")) for f in part_files])
    np.save(emb_file, emb)
    meta.to_csv(meta_file, index=False)
    timing_file.write_text(json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")
    for f in part_files:
        for x in f:
            x.unlink(missing_ok=True)
    print(f"전체 저장 완료: {emb_file.name}, {meta_file.name}, {timing_file.name}")
    return emb, meta, timing, False


# ---------------------------------------------------------------
# 처리 시간을 잰 장치 표기 (임베딩 메타에 기록된 실제 실행 장치를 읽음)
# ---------------------------------------------------------------
def recorded_device(timing):
    """임베딩 처리시간 json에 기록된 실제 실행 장치 ("GPU" / "CPU" / 섞였으면 "CPU+GPU" / "기록 없음").

    셀을 실행하는 지금의 장치가 아니라, 임베딩을 실제로 만든 장치를 돌려준다.
    (예: 임베딩은 CPU로 만들고 나중에 GPU 세션에서 집계하면, 지금 장치로 표기하면 틀림)
    """
    env = (timing or {}).get("environment")
    envs = env if isinstance(env, list) else [env]
    devs = sorted({e.get("execution_device") for e in envs if isinstance(e, dict)} - {None})
    if not devs:
        return "기록 없음"
    return devs[0] if len(devs) == 1 else "+".join(devs)


def time_note(device):
    """처리 시간 기록에 붙일 설명."""
    if device == "GPU":
        return "GPU 측정값"
    if device == "CPU":
        return "CPU 측정값이라 GPU 시간과 비교 불가"
    return f"{device} 측정값 (장치가 섞였거나 기록이 없어 GPU 시간과 비교 불가)"
