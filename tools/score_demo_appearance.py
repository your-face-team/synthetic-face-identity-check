"""조건별 사진 목록으로 SSIM과 1−LPIPS 외형 점수만 계산한다.

사람을 식별하거나 신원 점수·통과/실패 판정을 계산하지 않는다.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
VERSION_PACKAGES = ("numpy", "opencv-python", "scikit-image", "torch", "torchvision", "lpips")
OPENCV_PACKAGES = ("opencv-python", "opencv-python-headless", "opencv-contrib-python",
                   "opencv-contrib-python-headless")


def collect_versions() -> dict[str, str | None]:
    """계산 전에 버전을 기록한다. 메타정보가 없다는 이유로 결과를 잃지 않는다.

    OpenCV는 같은 cv2 모듈을 제공하는 배포판 이름이 여러 개다. 대체 배포판을
    찾으면 기존 opencv-python 항목을 채우고 실제 배포판 이름도 별도로 남긴다.
    """
    versions = {}
    for name in VERSION_PACKAGES:
        versions[name] = None
        candidates = OPENCV_PACKAGES if name == "opencv-python" else (name,)
        for distribution in candidates:
            try:
                value = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                continue
            versions[name] = value
            if distribution != name:
                versions[distribution] = value
            break
    return versions


def load_pairs(path: Path) -> tuple[dict, list[dict]]:
    """파일명으로 지정한 비교 관계와 경로만 확인한다. 사진은 아직 읽지 않는다."""
    path = path.resolve()
    if not path.is_relative_to(REPO / "results"):
        raise ValueError("비교 목록과 결과는 저장소의 results/ 아래에 두세요.")
    document = json.loads(path.read_text(encoding="utf-8"))
    pairs = document["pairs"]
    if not pairs or document["pair_count"] != len(pairs):
        raise ValueError("비교 목록의 쌍 수가 맞지 않습니다.")
    if len({pair["pair_id"] for pair in pairs}) != len(pairs):
        raise ValueError("비교 번호가 중복됩니다.")
    for pair in pairs:
        for key in ("baseline_image", "comparison_image"):
            image_path = (path.parent / pair[key]).resolve()
            if not image_path.is_relative_to(path.parent):
                raise ValueError("사진은 비교 목록과 같은 폴더 아래에 있어야 합니다.")
            if not image_path.is_file():
                raise FileNotFoundError(f"사진이 없습니다: {pair[key]}")
    return document, pairs


def calculate(pairs_path: Path, document: dict, pairs: list[dict]) -> Path:
    # 모델 학습 파일은 프로젝트 전용 가상환경 안에서 불러온다.
    os.environ["TORCH_HOME"] = str(REPO / ".venv" / "torch_home")
    checkpoint = REPO / ".venv/torch_home/hub/checkpoints/alexnet-owt-7be5be79.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError("LPIPS 학습 파일이 없습니다. 설치 상태를 먼저 확인하세요.")
    # 오래 걸리는 점수 계산이 끝난 뒤 버전 조회 때문에 저장이 중단되지 않게 한다.
    versions = collect_versions()
    opencv_distribution = next((name for name in OPENCV_PACKAGES[1:] if name in versions),
                               "opencv-python" if versions["opencv-python"] is not None else None)
    sys.path.insert(0, str(REPO))
    import cv2
    import numpy as np
    import torch
    from src import metrics

    torch.manual_seed(2026)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    print("외형 점수 계산 준비 중 — CPU / SSIM / LPIPS(AlexNet)", flush=True)
    scorer = metrics.LpipsSim(device="cpu")
    expected_size = tuple(document["input_size"])
    rows = []
    for index, pair in enumerate(pairs, 1):
        row = {key: pair[key] for key in (
            "pair_id", "group", "condition", "baseline_image", "comparison_image")}
        try:
            a = metrics.load_rgb(pairs_path.parent / pair["baseline_image"])
            b = metrics.load_rgb(pairs_path.parent / pair["comparison_image"])
            # 준비한 입력을 그대로 사용하고 여기서 다시 축소하지 않는다.
            if a.shape[:2] != expected_size or b.shape[:2] != expected_size:
                raise ValueError(f"입력 크기가 {expected_size}와 다릅니다.")
            ssim = metrics.ssim(a, b)
            similarity, _ = scorer([a], [b], batch_size=1, desc=pair["pair_id"])
            similarity = float(similarity[0])
            if not np.isfinite([ssim, similarity]).all():
                raise ValueError("계산 결과에 NaN 또는 무한대가 있습니다.")
            row.update(status="ok", ssim=ssim, lpips=1.0 - similarity,
                       lpips_similarity=similarity, error=None)
            print(f"[{index}/{len(pairs)}] {pair['pair_id']}: "
                  f"SSIM={ssim:.4f}, 1−LPIPS={similarity:.4f}", flush=True)
        except (OSError, ValueError, cv2.error) as exc:
            row.update(status="error", ssim=None, lpips=None,
                       lpips_similarity=None, error=str(exc))
            print(f"[{index}/{len(pairs)}] {pair['pair_id']}: 계산 실패 — {exc}", flush=True)
        rows.append(row)

    now = datetime.now(ZoneInfo("Asia/Seoul"))
    output = pairs_path.parent / ("외형점수_" + now.strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir()
    report = {
        "created_at": now.isoformat(), "device": "cpu", "lpips_network": "alex",
        "purpose": document["purpose"], "preprocessing": document["preprocessing"],
        "input_size": list(expected_size), "pair_count": len(rows),
        "success_count": sum(row["status"] == "ok" for row in rows),
        "versions": versions, "opencv_distribution": opencv_distribution,
        "interpretation": "SSIM과 1−LPIPS는 클수록 외형이 비슷함. 신원·유출·안전 여부는 판정하지 않음.",
        "rows": rows,
    }
    (output / "scores.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["외형 점수 계산 결과", f"계산 시각: {now.isoformat()}",
             f"성공: {report['success_count']} / {len(rows)}쌍", "",
             "SSIM과 1−LPIPS는 높을수록 외형이 비슷합니다.",
             "1−LPIPS는 음수가 나올 수도 있으며, 0~1로 강제 보정하지 않습니다.",
             "기존 안전성 기준으로 통과/실패 판정을 하지 않은 원점수입니다.", ""]
    for row in rows:
        if row["status"] == "ok":
            lines.append(f"{row['pair_id']} | SSIM {row['ssim']:.6f} | "
                         f"1−LPIPS {row['lpips_similarity']:.6f}")
        else:
            lines.append(f"{row['pair_id']} | 계산 실패 | {row['error']}")
    lines.extend(["", "일부 사진은 배경·복장·구도도 달라졌습니다. 물리적 촬영 거리 변화는 미확인입니다.",
                  "따라서 점수 변화를 한 조건만의 효과로 해석하지 않습니다."])
    (output / "결과보기.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n계산 완료: {report['success_count']}/{len(rows)}쌍", flush=True)
    print(f"결과 폴더: {output}", flush=True)
    if report["success_count"] != len(rows):
        raise RuntimeError("계산 실패한 쌍이 있습니다. 결과보기.txt를 확인하세요.")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True, help="appearance_pairs.json 경로")
    parser.add_argument("--validate-only", action="store_true", help="경로만 확인하고 계산하지 않음")
    args = parser.parse_args()
    pairs_path = args.pairs.resolve()
    try:
        document, pairs = load_pairs(pairs_path)
        if args.validate_only:
            print(f"비교 목록과 파일 경로 확인 완료: {len(pairs)}쌍. 점수는 계산하지 않았습니다.")
        else:
            calculate(pairs_path, document, pairs)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"실행을 완료하지 못했습니다: {exc}\n")
