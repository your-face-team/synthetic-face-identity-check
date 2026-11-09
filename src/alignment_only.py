"""얼굴 위치 검출과 5점 정렬만 수행한다. 사진·특징값을 저장하지 않는다.

YuNet의 눈·코·입꼬리 좌표로 회전·크기·위치를 맞춘 112×112 RGB 배열을
메모리에서 만든다. 사람 식별, 신원 점수, 속성 추정 기능은 포함하지 않는다.
기존 ``src.face``의 검출기와는 다른 전처리이므로 결과 출처에 구분해 기록한다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


CROP_SIZE = 112
DETECTION_MAX_SIDE = 640
PAD_RATIO = 0.25
ALIGNMENT_METHOD = "YuNet 5점 검출 + 결정적 유사변환 + 112×112 RGB 크롭"
# 좌표 순서는 이미지 왼쪽 눈·오른쪽 눈·코·왼쪽 입꼬리·오른쪽 입꼬리다.
TEMPLATE_112 = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
], dtype=np.float64)


class AlignmentError(ValueError):
    """정렬 실패 이유와 검출 재시도 여부를 함께 전달한다."""

    def __init__(self, message: str, metadata: dict[str, Any] | None = None):
        super().__init__(message)
        self.metadata = dict(metadata or {})
        self.retried = bool(self.metadata.get("retried", False))


def load_detector(model_path: str | Path):
    """로컬 YuNet 모델을 CPU 검출기로 연다. 모델을 다운로드하지 않는다."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"YuNet 검출 모델이 없습니다: {path}")
    return cv2.FaceDetectorYN.create(
        str(path), "", (320, 320), 0.9, 0.3, 5000,
    )


def similarity_transform(source: np.ndarray, target: np.ndarray = TEMPLATE_112) -> np.ndarray:
    """5점에 맞는 회전·동일축척·평행이동을 SVD로 구한다. 난수는 쓰지 않는다."""
    source, target = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if source.shape != (5, 2) or target.shape != (5, 2):
        raise AlignmentError("정렬 좌표는 5×2 배열이어야 합니다.")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise AlignmentError("정렬 좌표에 NaN이나 무한대가 있습니다.")
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    source_centered, target_centered = source-source_mean, target-target_mean
    if np.linalg.matrix_rank(source_centered) < 2 or np.linalg.matrix_rank(target_centered) < 2:
        raise AlignmentError("5점 좌표가 겹치거나 한 직선에 있어 정렬할 수 없습니다.")
    variance = float(np.sum(source_centered**2) / len(source))
    if not np.isfinite(variance) or variance <= np.finfo(np.float64).eps:
        raise AlignmentError("정렬 좌표의 분산이 너무 작습니다.")
    covariance = target_centered.T @ source_centered / len(source)
    u, singular_values, vt = np.linalg.svd(covariance)
    direction = np.ones(2, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        direction[-1] = -1
    rotation = u @ np.diag(direction) @ vt
    scale = float(np.sum(singular_values * direction) / variance)
    if not np.isfinite(scale) or scale <= np.finfo(np.float64).eps:
        raise AlignmentError("정렬 배율이 유효하지 않습니다.")
    linear = scale * rotation
    translation = target_mean-linear @ source_mean
    transform = np.column_stack((linear, translation))
    if not np.isfinite(transform).all() or np.linalg.det(linear) <= 0:
        raise AlignmentError("정렬 변환이 유효하지 않습니다.")
    return transform


def _detect(detector, rgb: np.ndarray):
    """최대 변 640으로 검출하고, 상자와 5점을 입력 이미지 좌표로 되돌린다."""
    height, width = rgb.shape[:2]
    scale = min(1.0, DETECTION_MAX_SIDE / max(height, width))
    detection_width = max(1, int(round(width * scale)))
    detection_height = max(1, int(round(height * scale)))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if (detection_width, detection_height) != (width, height):
        bgr = cv2.resize(bgr, (detection_width, detection_height), interpolation=cv2.INTER_AREA)
    detector.setInputSize((detection_width, detection_height))
    _, faces = detector.detect(bgr)
    if faces is None or len(faces) == 0:
        return None
    faces = np.asarray(faces, dtype=np.float64)
    if faces.ndim != 2 or faces.shape[1] != 15:
        raise AlignmentError("검출 결과가 YuNet 15열 형식과 다릅니다.")
    if (not np.isfinite(faces).all() or (faces[:, 2:4] <= 0).any()
            or (faces[:, 14] < 0).any() or (faces[:, 14] > 1).any()):
        raise AlignmentError("검출 상자나 좌표가 유효하지 않습니다.")
    # 축소 이미지에서 선택한 얼굴은 원래 이미지에서 선택한 얼굴과 동일하다.
    # 반올림으로 가로·세로 배율이 조금 달라질 수 있어 각 축을 따로 복원한다.
    xy_scale = np.array([width/detection_width, height/detection_height])
    boxes = faces[:, :4].copy()
    boxes[:, :2] *= xy_scale
    boxes[:, 2:4] *= xy_scale
    centers = boxes[:, :2] + boxes[:, 2:4]/2
    distance = np.sum((centers-np.array([width/2, height/2]))**2, axis=1)
    index = int(np.argmin(distance))
    keypoints = faces[index, 4:14].reshape(5, 2) * xy_scale
    return boxes[index], keypoints, float(faces[index, 14]), len(faces)


def align_face_rgb(rgb_uint8: np.ndarray, detector) -> tuple[np.ndarray, dict[str, Any]]:
    """얼굴 검출→실패 시 여백 재시도→5점 정렬을 수행해 RGB 크롭과 메타를 반환한다.

    한 사진에 얼굴이 여럿이면 상자 중심이 사진 중앙에 가장 가까운 얼굴을 쓴다.
    최종 검출/정렬 실패는 ``AlignmentError``이며 ``error.metadata``에 재시도
    여부가 남는다. 다른 사진·신원 모델과 비교하지 않고 크롭을 저장하지 않는다.
    """
    if (not isinstance(rgb_uint8, np.ndarray) or rgb_uint8.dtype != np.uint8
            or rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3
            or min(rgb_uint8.shape[:2]) < 2):
        raise AlignmentError("입력은 가로·세로 2 이상인 RGB uint8 배열이어야 합니다.")
    height, width = rgb_uint8.shape[:2]
    metadata: dict[str, Any] = {
        "detected": False, "retried": False, "face_count": 0,
        "confidence": None, "score": None, "source_size": [width, height],
        "method": ALIGNMENT_METHOD, "crop_size": [CROP_SIZE, CROP_SIZE],
    }
    try:
        found = _detect(detector, rgb_uint8)
        if found is None:
            metadata["retried"] = True
            top, left = int(round(height * PAD_RATIO)), int(round(width * PAD_RATIO))
            padded = cv2.copyMakeBorder(rgb_uint8, top, top, left, left, cv2.BORDER_CONSTANT, value=0)
            found = _detect(detector, padded)
            if found is not None:
                box, keypoints, confidence, face_count = found
                box[:2] -= np.array([left, top])
                keypoints -= np.array([left, top])
                found = box, keypoints, confidence, face_count
        if found is None:
            raise AlignmentError("여백을 붙여 다시 시도한 뒤에도 얼굴을 검출하지 못했습니다.", metadata)
        box, keypoints, confidence, face_count = found
        transform = similarity_transform(keypoints)
        crop = cv2.warpAffine(
            rgb_uint8, transform, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
        )
        metadata.update(
            detected=True, face_count=int(face_count), confidence=confidence, score=confidence,
            bbox_xywh=box.tolist(), keypoints=keypoints.tolist(), transform=transform.tolist(),
        )
        return crop, metadata
    except AlignmentError as error:
        merged = dict(metadata)
        merged.update(error.metadata)
        raise AlignmentError(str(error), merged) from error
    except (cv2.error, np.linalg.LinAlgError, ValueError) as error:
        raise AlignmentError(f"얼굴 정렬 실패: {type(error).__name__}: {error}", metadata) from error
