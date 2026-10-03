"""데이터셋 다운로드·보관·점검용 공통 함수 모음 (Colab 전용).

보관 구조
- Google Drive: /content/drive/MyDrive/sfic/archives/<이름>.tar  (데이터셋마다 압축파일 1개)
- 작업 폴더  : /content/data/<이름>/                            (사용할 때 Drive에서 풀어서 씀)

작은 파일 수만 개를 Drive에 직접 복사하면 매우 느리기 때문에,
Colab 로컬 디스크에서 작업한 뒤 .tar 파일 하나로 묶어 Drive에 올린다.

주의: 이 모듈은 얼굴 이미지를 화면에 띄우거나 결과물로 저장하지 않는다.
      (숫자·파일명·해상도 같은 정보만 출력)
"""

import os
import random
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

# ---------------------------------------------------------------
# 기본 경로와 설정
# ---------------------------------------------------------------
DRIVE_ARCHIVE_DIR = Path("/content/drive/MyDrive/sfic/archives")  # Drive 보관 위치
DATA_ROOT = Path("/content/data")  # 압축을 풀어서 쓰는 작업 위치
LOCAL_TMP = Path("/content/tmp_archives")  # 압축파일을 Drive에 올리기 전 임시로 만드는 곳
DONE_MARK = ".prepared"  # 준비가 끝난 데이터셋 폴더에 남기는 표시 파일

# 이미지로 취급할 확장자
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".pgm", ".bmp", ".gif", ".tif", ".tiff"}

SEED = 42  # 점검용 표본을 뽑을 때 쓰는 고정 난수 시드


# ---------------------------------------------------------------
# 실패 안내
# ---------------------------------------------------------------
def explain_error(e, what):
    """오류를 받아 원인과 다음 행동을 한국어로 출력한다."""
    name = type(e).__name__
    msg = str(e)
    low = (name + " " + msg).lower()

    if "secretnotfound" in low or "notebookaccess" in low:
        action = ("Colab 왼쪽 열쇠 아이콘(보안 비밀)에 KAGGLE_USERNAME, KAGGLE_KEY를 등록하고 "
                  "'노트북 액세스'를 켠 뒤 이 셀을 다시 실행하세요.")
    elif "401" in low or "unauthorized" in low:
        action = ("Kaggle 인증에 실패했습니다. kaggle.com > Settings > API에서 새 토큰을 만들고 "
                  "보안 비밀 KAGGLE_USERNAME, KAGGLE_KEY 값을 다시 확인하세요.")
    elif "403" in low or "forbidden" in low:
        action = ("접근이 거부되었습니다. 브라우저에서 해당 데이터셋 페이지를 열어 "
                  "이용 약관 동의(필요한 경우)를 하거나, Kaggle 계정의 전화번호 인증 여부를 확인하세요.")
    elif "404" in low or "not found" in low or "doesn't exist" in low:
        action = "데이터셋 주소가 바뀌었거나 삭제되었을 수 있습니다. 해당 페이지가 열리는지 확인하고 알려주세요."
    elif "no space" in low or "quota" in low or "errno 28" in low:
        action = ("저장 공간이 부족합니다. Colab 디스크 또는 Google Drive 남은 용량을 확인하세요. "
                  "(런타임 > 세션 다시 시작 후 다시 실행하면 임시 파일이 정리됩니다)")
    elif any(k in low for k in ("timeout", "timed out", "connection", "temporarily", "network", "remote end")):
        action = "네트워크 문제로 보입니다. 잠시 후 이 셀을 다시 실행하세요."
    else:
        action = "예상하지 못한 오류입니다. 위 메시지를 그대로 복사해서 알려주세요."

    print(f"\n[실패] {what}")
    print(f"  원인     : {name}: {msg[:500]}")
    print(f"  다음 행동: {action}")


# ---------------------------------------------------------------
# Kaggle 준비
# ---------------------------------------------------------------
def setup_kaggle():
    """Colab 보안 비밀에서 Kaggle 계정 정보를 읽어 환경변수로 등록한다."""
    from google.colab import userdata  # Colab에서만 존재하므로 함수 안에서 import

    os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")
    os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")
    try:
        import kagglehub  # noqa: F401
    except ImportError:
        subprocess.run(["pip", "install", "-q", "kagglehub"], check=True)


def kaggle_download(ref):
    """Kaggle 데이터셋을 내려받고, 압축이 풀린 폴더 경로를 돌려준다."""
    import kagglehub

    print(f"Kaggle에서 다운로드 중: {ref}")
    return Path(kagglehub.dataset_download(ref))


# ---------------------------------------------------------------
# Drive 보관 / 풀기
# ---------------------------------------------------------------
def archive_path(name):
    return DRIVE_ARCHIVE_DIR / f"{name}.tar"


def is_ready(name):
    """/content/data/<이름>/ 이 이미 준비되어 있는지 확인."""
    return (DATA_ROOT / name / DONE_MARK).exists()


def restore_from_drive(name):
    """Drive에 압축파일이 있으면 /content/data에 풀고 True, 없으면 False."""
    target = DATA_ROOT / name
    if is_ready(name):
        print(f"[{name}] 이미 {target} 에 준비되어 있어 건너뜁니다.")
        return True

    archive = archive_path(name)
    if not archive.exists():
        return False

    size_gb = archive.stat().st_size / 1e9
    print(f"[{name}] Drive에 압축파일이 있어 다운로드를 건너뜁니다. ({archive}, {size_gb:.2f} GB)")
    print(f"[{name}] {target} 에 압축을 푸는 중...")
    if target.exists():
        shutil.rmtree(target)  # 이전에 풀다 만 잔여물 정리
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xf", str(archive), "-C", str(DATA_ROOT)], check=True)
    (target / DONE_MARK).touch()
    print(f"[{name}] 풀기 완료")
    return True


def save_to_drive(name):
    """/content/data/<이름>/ 을 .tar 1개로 묶어 Drive에 보관한다."""
    target = DATA_ROOT / name
    LOCAL_TMP.mkdir(parents=True, exist_ok=True)
    local_tar = LOCAL_TMP / f"{name}.tar"

    print(f"[{name}] 압축파일 만드는 중...")
    # 이미지는 이미 압축된 형식이라 추가 압축 없이 묶기만 함 (빠름)
    subprocess.run(["tar", "-cf", str(local_tar), "-C", str(DATA_ROOT), name], check=True)

    print(f"[{name}] Drive에 올리는 중... ({local_tar.stat().st_size / 1e9:.2f} GB)")
    DRIVE_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    final = archive_path(name)
    partial = final.with_name(final.name + ".part")  # 올리다 끊겨도 완성본으로 착각하지 않도록 임시 이름 사용
    shutil.copyfile(local_tar, partial)
    os.replace(partial, final)
    local_tar.unlink()

    (target / DONE_MARK).touch()
    print(f"[{name}] Drive 보관 완료: {final}")


def prepare_dataset(name, download_fn):
    """데이터셋 준비의 공통 흐름.

    1) 이미 /content/data/<이름> 이 있으면 건너뜀
    2) Drive에 압축파일이 있으면 풀기만 함
    3) 둘 다 없으면 download_fn(대상폴더)로 내려받은 뒤 Drive에 보관
    """
    if restore_from_drive(name):
        return DATA_ROOT / name

    target = DATA_ROOT / name
    if target.exists():
        shutil.rmtree(target)  # 이전 실행에서 실패한 잔여물 정리
    target.mkdir(parents=True)

    download_fn(target)
    save_to_drive(name)
    return target


# ---------------------------------------------------------------
# 파일 탐색
# ---------------------------------------------------------------
def list_images(root):
    """폴더 아래의 모든 이미지 파일 경로를 정렬해서 돌려준다 (숨김 파일 제외)."""
    root = Path(root)
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")
    )


def copy_tree(src, dst):
    """폴더 전체를 복사 (대상 폴더가 있어도 덮어쓰며 합침)."""
    shutil.copytree(src, dst, dirs_exist_ok=True)


def write_source(target, text):
    """어떤 출처에서 받았는지 SOURCE.txt로 기록하고 화면에도 출력."""
    (Path(target) / "SOURCE.txt").write_text(text + "\n", encoding="utf-8")
    print(f"사용한 출처: {text}")


# ---------------------------------------------------------------
# 점검 (얼굴은 띄우지 않고 숫자만 출력)
# ---------------------------------------------------------------
def is_grayscale(path):
    """이미지가 흑백인지 판정. 컬러 형식으로 저장됐어도 R=G=B면 흑백으로 본다."""
    with Image.open(path) as im:
        if im.mode in ("1", "L", "I", "I;16", "F"):
            return True
        arr = np.asarray(im.convert("RGB"))
    return bool((arr[..., 0] == arr[..., 1]).all() and (arr[..., 1] == arr[..., 2]).all())


def tree_lines(root, depth=2, max_items=5, _level=0):
    """폴더 구조를 상위 depth 단계까지 문자열 목록으로 만든다 (항목이 많으면 일부만)."""
    root = Path(root)
    entries = sorted(p for p in root.iterdir() if not p.name.startswith("."))
    lines = []
    for p in entries[:max_items]:
        indent = "  " * (_level + 1)
        if p.is_dir():
            n = sum(1 for _ in p.iterdir())
            lines.append(f"{indent}{p.name}/  ({n}개 항목)")
            if _level + 1 < depth:
                lines += tree_lines(p, depth, max_items, _level + 1)
        else:
            lines.append(f"{indent}{p.name}")
    if len(entries) > max_items:
        lines.append(f"{'  ' * (_level + 1)}... 외 {len(entries) - max_items}개")
    return lines


def summarize(name, image_subdir=".", person_fn=None, sample_size=500):
    """데이터셋 하나를 점검해 요약 dict를 돌려준다.

    - 이미지 수·파일 형식은 전체 기준
    - 해상도·흑백 여부는 고정 시드로 뽑은 표본(최대 sample_size장) 기준
    - person_fn(이미지 경로 목록) -> 인물 수 (없으면 "해당 없음")
    """
    root = DATA_ROOT / name
    images = list_images(root / image_subdir)
    row = {"데이터셋": name, "이미지 수": len(images)}
    if not images:
        return row

    row["인물 수"] = person_fn(images) if person_fn else "해당 없음"

    sample = images if len(images) <= sample_size else random.Random(SEED).sample(images, sample_size)
    sizes = Counter()
    gray = 0
    for p in sample:
        with Image.open(p) as im:
            sizes[f"{im.size[0]}×{im.size[1]}"] += 1
        gray += is_grayscale(p)

    row["해상도(표본)"] = ", ".join(f"{s} ({c}장)" for s, c in sizes.most_common(3))
    if len(sizes) > 3:
        row["해상도(표본)"] += f" 외 {len(sizes) - 3}종"
    row["파일 형식"] = ", ".join(f"{e} ({c})" for e, c in Counter(p.suffix.lower() for p in images).most_common())
    if gray == len(sample):
        row["흑백/컬러"] = "흑백"
    elif gray == 0:
        row["흑백/컬러"] = "컬러"
    else:
        row["흑백/컬러"] = f"혼합 (흑백 {gray}/{len(sample)})"
    row["표본 수"] = len(sample)
    row["파일명 예시"] = ", ".join(p.name for p in images[:5])
    return row


def persons_by_parent(images):
    """인물별 폴더에 사진이 들어 있는 구조: 상위 폴더 이름의 종류 수 = 인물 수."""
    return len({p.parent.name for p in images})


def lfw_rel_path(name, num):
    """LFW 사진의 상대 경로. 예: ('Aaron_Eckhart', 1) -> 'Aaron_Eckhart/Aaron_Eckhart_0001.jpg'"""
    return f"{name}/{name}_{num:04d}.jpg"


def read_lfw_pairs(pairs_path):
    """LFW 공식 평가쌍 파일(pairs.txt)을 읽는다.

    파일 구조: 첫 줄 '10 300' (10개 fold, fold마다 동일인 300쌍 + 타인 300쌍)
    - 동일인 쌍: 이름  번호1  번호2
    - 타인 쌍  : 이름1 번호1  이름2 번호2

    돌려주는 값: [(사진1 상대경로, 사진2 상대경로, 동일인 여부, fold 번호), ...]
    """
    lines = Path(pairs_path).read_text().strip().splitlines()
    n_folds, per_fold = map(int, lines[0].split()[:2])
    pairs = []
    for line in lines[1:]:
        f = line.split()
        if len(f) == 3:
            a, b, same = (f[0], int(f[1])), (f[0], int(f[2])), True
        elif len(f) == 4:
            a, b, same = (f[0], int(f[1])), (f[2], int(f[3])), False
        else:
            continue  # 형식이 다른 줄은 무시
        fold = len(pairs) // (2 * per_fold)
        pairs.append((lfw_rel_path(*a), lfw_rel_path(*b), same, fold))
    return pairs


def check_lfw_pairs(root):
    """LFW 평가쌍이 6,000쌍(동일인 3,000 + 타인 3,000)이고 사진이 모두 있는지 확인."""
    root = Path(root)
    pairs = read_lfw_pairs(root / "pairs.txt")
    n_same = sum(p[2] for p in pairs)
    n_folds = len({p[3] for p in pairs})
    missing = sum(
        not (root / "lfw" / rel).exists()
        for a, b, _, _ in pairs for rel in (a, b)
    )
    print(f"LFW 평가쌍: 총 {len(pairs):,}쌍 (동일인 {n_same:,} / 타인 {len(pairs) - n_same:,}), "
          f"fold {n_folds}개, 없는 사진 {missing}장")
    ok = len(pairs) == 6000 and n_same == 3000 and n_folds == 10 and missing == 0
    if not ok:
        print("→ 확인 필요: 기준(6,000쌍, 동일인 3,000쌍, 10 fold, 없는 사진 0장)과 다릅니다.")
    return ok


def persons_by_subject(images):
    """파일명에 subject01 같은 번호가 있는 구조 (Yale Face)."""
    ids = {m.group(1) for p in images if (m := re.search(r"subject(\d+)", p.name, re.I))}
    return len(ids)


def copy_large_file(src, dst, tries=3, chunk=64 * 1024 * 1024):
    """큰 파일(예: IDiff-Face zip 10GB)을 진행 막대와 함께 복사. 실패하면 잠시 쉬었다가 다시 시도.

    - 이미 같은 크기로 복사되어 있으면 건너뛴다 (다시 실행할 때 시간 절약)
    - 임시 이름(.part)으로 복사한 뒤 크기가 맞을 때만 최종 이름으로 바꾼다
    """
    import time

    from tqdm.auto import tqdm

    src, dst = Path(src), Path(dst)
    size = src.stat().st_size
    if dst.exists() and dst.stat().st_size == size:
        print(f"이미 복사되어 있습니다: {dst} ({size / 1e9:.2f} GB) → 건너뜀")
        return
    free = shutil.disk_usage(dst.parent).free
    print(f"복사할 크기 {size / 1e9:.2f} GB / 남은 디스크 {free / 1e9:.1f} GB")
    if free < size * 1.2:
        raise RuntimeError("디스크가 부족합니다. 런타임 > 세션 다시 시작 후 다시 실행해 주세요.")
    for t in range(1, tries + 1):
        tmp = dst.with_name(dst.name + ".part")
        try:
            with open(src, "rb") as fi, open(tmp, "wb") as fo, \
                 tqdm(total=size, unit="B", unit_scale=True, desc=f"복사 (시도 {t}/{tries})") as bar:
                while True:
                    buf = fi.read(chunk)
                    if not buf:
                        break
                    fo.write(buf)
                    bar.update(len(buf))
            if tmp.stat().st_size != size:
                raise IOError(f"복사된 크기가 다릅니다 ({tmp.stat().st_size} != {size})")
            tmp.rename(dst)
            print("복사 완료")
            return
        except Exception as e:
            explain_error(e, f"파일 복사 (시도 {t}/{tries})")
            tmp.unlink(missing_ok=True)
            time.sleep(15 * t)
    raise RuntimeError("복사에 계속 실패했습니다. Drive 파일이 열리는지 확인한 뒤 다시 실행해 주세요.")
