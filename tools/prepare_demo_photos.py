"""사용자가 조건을 표시한 사진의 입력 사본을 준비한다. 신원 비교는 하지 않는다.

실행: .venv/bin/python tools/prepare_demo_photos.py 원본폴더 새출력폴더
필요 패키지: Pillow. 출력폴더는 data/ 또는 results/ 안에 둔다.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import unicodedata

from PIL import Image, ImageOps, __version__ as pillow_version


CONDITIONS = ("기준", "각도", "표정", "조명", "안경", "모자")
EXTENSIONS = {".jpg", ".jpeg", ".mpo", ".png", ".bmp", ".webp"}


def labeled_inputs(source: Path) -> list[tuple[Path, str, str]]:
    """사람/조건은 사진에서 추정하지 않고 사용자가 적은 파일명만 읽는다."""
    items = []
    seen = set()
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        stem = re.sub(r"\s+", "", unicodedata.normalize("NFC", path.stem))
        match = re.fullmatch(r"([A-Za-z0-9]+)_(" + "|".join(CONDITIONS) + r")", stem)
        if not match:
            raise ValueError(f"파일명에 구분 기호와 조건이 필요합니다: {path.name}")
        group, condition = match.group(1).upper(), match.group(2)
        if (group, condition) in seen:
            raise ValueError(f"같은 구분/조건이 중복되었습니다: {group}_{condition}")
        seen.add((group, condition))
        items.append((path, group, condition))
    if not items:
        raise ValueError("처리할 사진이 없습니다.")
    for group in {group for _, group, _ in items}:
        if (group, "기준") not in seen:
            raise ValueError(f"기준 사진이 없습니다: {group}")
    return sorted(items, key=lambda item: (item[1], CONDITIONS.index(item[2])))


def clean_rgb(image: Image.Image) -> Image.Image:
    """EXIF/GPS 등 메타데이터가 파생본으로 전달되지 않게 새 RGB 버퍼를 쓴다."""
    rgb = image.convert("RGB")
    return Image.frombytes("RGB", rgb.size, rgb.tobytes())


def prepare(source: Path, output: Path) -> dict:
    source, output = source.resolve(), output.resolve()
    repo = Path(__file__).resolve().parents[1]
    # 사진과 개인 파일명이 실수로 커밋되지 않도록 기존 제외 폴더 아래에만 출력한다.
    if not any(output.is_relative_to(repo / parent) for parent in ("data", "results")):
        raise ValueError("출력은 이 저장소의 data/ 또는 results/ 아래에 두세요.")
    if output.exists():
        raise FileExistsError("덮어쓰지 않습니다. 새 출력폴더를 지정하세요.")
    if source == output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError("원본과 출력폴더는 서로 분리해야 합니다.")
    items = labeled_inputs(source)
    # mkdir가 성공한 뒤에만 이번 실행의 출력으로 소유한다. 기존 폴더나
    # mkdir 직전 다른 실행이 만든 폴더는 아래 정리 대상이 되지 않는다.
    output.mkdir(parents=True)
    try:
        return _prepare_new_output(items, output)
    except BaseException as error:
        # 하위 폴더 생성, 이미지 읽기/쓰기, 최종 검증 중 어느 단계가 실패해도
        # 이번 실행이 새로 만든 출력만 정리한다. 원본 폴더는 건드리지 않는다.
        try:
            shutil.rmtree(output)
        except FileNotFoundError:
            pass
        except OSError as cleanup_error:
            raise RuntimeError(
                f"사진 준비에 실패했고 새 출력폴더도 자동 정리하지 못했습니다: "
                f"{output} ({cleanup_error}). 원본은 변경하지 않았습니다."
            ) from error
        raise


def _prepare_new_output(items: list[tuple[Path, str, str]], output: Path) -> dict:
    """이번 실행이 새로 만든 폴더 안에서 사본과 기록을 완성한다."""
    for name in ("originals", "square", "112"):
        (output / name).mkdir()

    records = []
    for path, group, condition in items:
        stem = f"{group}_{condition}"
        with Image.open(path) as raw:
            raw.seek(0)  # iPhone MPO도 첫 프레임만 사용한다.
            original_size = list(raw.size)
            image_format = raw.format
            frames = getattr(raw, "n_frames", 1)
            orientation = raw.getexif().get(274)
            image = clean_rgb(ImageOps.exif_transpose(raw))
        width, height = image.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        box = (left, top, left + side, top + side)
        square = clean_rgb(image.crop(box))
        small = clean_rgb(square.resize((112, 112), Image.Resampling.LANCZOS))
        original_name = f"originals/{stem}{path.suffix.lower()}"
        square_name = f"square/{stem}.png"
        small_name = f"112/{stem}.png"
        shutil.copyfile(path, output / original_name)
        square.save(output / square_name)
        small.save(output / small_name)
        records.append({
            "group": group, "condition": condition,
            "source_name": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "original_copy": original_name, "square_copy": square_name,
            "small_copy": small_name, "format": image_format,
            "frames": frames, "selected_frame": 0,
            "exif_orientation": orientation, "original_size": original_size,
            "oriented_size": [width, height], "crop_box": list(box),
            "crop_review": "중앙 크롭: 프레이밍 확인 필요",
        })
        # 개인정보 메타데이터 제거와 출력 크기/색상은 실제 저장 파일을 다시 열어 확인한다.
        for relative, expected_size in ((square_name, (side, side)), (small_name, (112, 112))):
            with Image.open(output / relative) as saved:
                if saved.mode != "RGB" or saved.size != expected_size or saved.getexif():
                    raise RuntimeError(f"출력 규격 확인 실패: {relative}")
        if hashlib.sha256((output / original_name).read_bytes()).hexdigest() != records[-1]["sha256"]:
            raise RuntimeError(f"원본 사본 일치 확인 실패: {original_name}")

    manifest = {
        "version": 1, "pillow_version": pillow_version,
        "total": len(records),
        "counts": dict(sorted(Counter(item["group"] for item in records).items())),
        "preprocessing": "첫 프레임 → EXIF 회전 → 중앙 정사각 크롭 → Lanczos 112×112 축소",
        "scope": "입력 준비만 수행. 얼굴 검출·정렬·신원 점수·유출 판정은 수행하지 않음.",
        "crop_warning": "중앙 크롭은 얼굴 중심 자동 크롭이 아닙니다. 머리·턱 등이 잘리지 않았는지 확인하세요.",
        "records": records,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "처리설명.txt").write_text(
        "originals: 원본과 바이트가 같은 사본(파일명은 구분 기호_조건으로 정리).\n"
        "square: 회전 방향 보정 후 중앙을 정사각형으로 자른 고해상도 PNG.\n"
        "112: 정사각형 사본을 112×112 RGB PNG로 축소.\n"
        "파생본은 EXIF/GPS 제거. 원본은 변경하지 않음.\n"
        "주의: 얼굴 중심 자동 크롭이나 5점 정렬이 아니므로 프레이밍 확인 필요.\n"
        "기존 전체 이미지 SSIM/LPIPS 경로와 전처리가 다르므로 기존 임계값·점수와 직접 비교하지 않음.\n"
        "신원 점수/유출 판정 결과가 아니며, 사진/매핑표를 GitHub에 커밋하지 말 것.\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    """처리 실패는 짧은 안내와 종료 코드로 알리고 긴 트레이스백은 숨긴다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = prepare(args.source, args.output)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"사진 준비를 완료하지 못했습니다: {exc}\n")
    print(json.dumps({"total": result["total"], "counts": result["counts"], "output": str(args.output.resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
