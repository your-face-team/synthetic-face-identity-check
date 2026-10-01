"""그래프 공통 설정: 한글 글꼴, 색, 축 스타일.

- 색은 색각 이상(색맹) 검사를 통과한 두 색을 고정 순서로 사용한다.
  같은 사람 = 파랑, 다른 사람 = 주황 (모든 실험에서 같은 뜻으로 유지)
- 그래프에는 얼굴 이미지를 넣지 않는다 (점수 분포만).
"""

import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

# 색 (밝은 배경 기준)
SAME_COLOR = "#2a78d6"  # 같은 사람 쌍
DIFF_COLOR = "#eb6834"  # 다른 사람 쌍
INK = "#0b0b0b"  # 기준선·주요 글자
INK_2 = "#52514e"  # 보조 글자
MUTED = "#898781"  # 축 눈금 글자
GRID = "#e1e0d9"  # 격자선
AXIS = "#c3c2b7"  # 축선
SURFACE = "#fcfcfb"  # 그래프 배경

NANUM_PATH = Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")


def setup_korean_font():
    """Colab에 한글 글꼴(나눔고딕)을 설치·등록해 그래프의 한글이 깨지지 않게 한다."""
    if not NANUM_PATH.exists():
        print("한글 글꼴(나눔고딕) 설치 중... (처음 한 번, 약 30초)")
        r = subprocess.run("apt-get -qq install -y fonts-nanum", shell=True, capture_output=True, text=True)
        if r.returncode != 0 or not NANUM_PATH.exists():
            print("[경고] 한글 글꼴 설치 실패. 그래프의 한글이 네모로 보일 수 있습니다.")
            return
    font_manager.fontManager.addfont(str(NANUM_PATH))
    nanum = font_manager.FontProperties(fname=str(NANUM_PATH)).get_name()
    # 나눔고딕에 없는 글자는 DejaVu Sans로 대신 그림
    plt.rcParams["font.family"] = [nanum, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False  # 음수 기호 깨짐 방지


def label(text):
    """그래프에 들어가는 글자(제목·범례·축 이름)는 반드시 이 함수를 거친다.

    나눔고딕에는 수학 빼기 기호 '−'(U+2212)가 없어 네모로 깨지므로 일반 '-'로 바꾼다.
    (예: '1−LPIPS' → '1-LPIPS')
    """
    return str(text).replace("−", "-")


def style_axes(ax):
    """축을 눈에 덜 띄게 정리: 위·오른쪽 테두리 제거, 가로 격자선만 옅게."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
