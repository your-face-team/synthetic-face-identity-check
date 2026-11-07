"""통합 검사 도구 화면 (Streamlit, 발표 시연용 프로토타입).

실행: .venv/bin/python -m streamlit run tools/inspection_app.py
점수 계산과 판정은 모두 src/inspection.py에 있고, 이 파일은 화면만 담당한다.
얼굴 이미지는 화면에 띄우거나 저장하지 않는다 (올린 사진은 임시 폴더에서 계산한 뒤 바로 지운다).
"""

import sys
import tempfile
from pathlib import Path

# 저장소 최상위를 등록해야 src 모듈을 불러올 수 있다 (streamlit은 이 파일의 폴더만 등록함)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src import inspection as ins

SHOW = {
    ins.PASS: st.success,
    ins.APPEARANCE: st.error,
    ins.IDENTITY: st.warning,
    ins.UNKNOWN: st.info,
}


@st.cache_resource(show_spinner="얼굴인식 모델을 불러오는 중입니다 (처음 한 번만)...")
def get_models():
    """모델은 무거우므로 한 번만 불러와 계속 쓴다."""
    return ins.load_models()


def threshold_slider(label, default, key, disabled):
    """기준값 슬라이더. 키에 비교 방식·이미지 버전이 들어가 있어 바뀌면 그에 맞는 기본값으로 돌아간다."""
    return st.slider(label, 0.0, 1.0, value=default if default is not None else 0.0, step=0.001,
                     format="%.3f", key=key, disabled=disabled)


st.set_page_config(page_title="통합 검사 도구", page_icon="🔍", layout="wide")

# 저장된 외형 결과를 보여 주는 발표 화면은 모델이나 검사 설정을 읽기 전에 분기한다.
# 기존 통합 검사의 계산·판정 규칙은 그대로 유지한다.
screen = st.sidebar.radio("사용 화면", ["외형 점수 시연", "통합 검사"], key="app_screen")
if screen == "외형 점수 시연":
    from tools.appearance_demo_ui import render_appearance_demo

    render_appearance_demo()
    st.stop()

st.title("얼굴 합성데이터 통합 검사 도구")
st.caption("외형 검사(SSIM, 1−LPIPS)와 신원 검사(얼굴 임베딩 코사인 유사도)를 함께 수행합니다. 얼굴 이미지는 표시하거나 저장하지 않습니다.")

config = ins.load_config()

# ---- 왼쪽: 검사 조건과 기준값 ----
with st.sidebar:
    st.header("검사 조건")
    mode = st.radio("비교 방식", [ins.MODE_PAIR, ins.MODE_SEARCH], format_func=ins.MODE_NAMES.get,
                    help="한 쌍 비교는 1:1 기준, 폴더 검색은 검색 기준이 기본값입니다.")
    version = st.radio("이미지 버전", list(ins.VERSION_NAMES), format_func=ins.VERSION_NAMES.get)
    model = st.selectbox("신원 모델", list(config["identity"]),
                         index=list(config["identity"]).index(config["default_model"]))

    defaults = ins.default_thresholds(config, mode, version, model)
    missing = ins.missing_thresholds(defaults)

    st.header("기준값")
    suffix = f"{mode}_{version}_{model}"
    thresholds = {
        "ssim": threshold_slider("SSIM", defaults["ssim"], f"ssim_{suffix}", bool(missing)),
        "lpips_sim": threshold_slider("1−LPIPS", defaults["lpips_sim"], f"lpips_{suffix}", bool(missing)),
        "identity": threshold_slider("신원 유사도", defaults["identity"], f"id_{suffix}", bool(missing)),
    }
    st.caption("기본값은 실험 결과이며 config/inspection.json에서 바꿉니다.")

if missing:
    st.error(f"기준값이 설정되지 않아 판정할 수 없습니다: {', '.join(missing)}. config/inspection.json에 실험 결과를 넣어 주세요.")
    st.stop()

# ---- 입력 ----
rows = None
state_key = f"rows_{mode}"
if mode == ins.MODE_PAIR:
    left, right = st.columns(2)
    query_file = left.file_uploader("합성(또는 익명화) 사진", type=sorted(s[1:] for s in ins.IMAGE_SUFFIXES))
    reference_file = right.file_uploader("원본 사진", type=sorted(s[1:] for s in ins.IMAGE_SUFFIXES))
    if st.button("검사하기", type="primary", disabled=not (query_file and reference_file)):
        with st.spinner("점수를 계산하는 중입니다..."), tempfile.TemporaryDirectory() as tmp:
            # 파일 이름이 같아도 섞이지 않도록 폴더를 나눠 임시로 저장 (끝나면 자동 삭제)
            paths = []
            for sub, uploaded in (("query", query_file), ("reference", reference_file)):
                path = Path(tmp) / sub / Path(uploaded.name).name
                path.parent.mkdir()
                path.write_bytes(uploaded.getvalue())
                paths.append(path)
            try:
                st.session_state[state_key] = ins.score_pair(*paths, get_models(), config["image_size"])
            except FileNotFoundError:
                st.session_state.pop(state_key, None)
                st.error("사진을 읽지 못했습니다. 파일이 손상되지 않았는지 확인해 주세요.")
else:
    left, right = st.columns(2)
    query_dir = left.text_input("합성(또는 익명화) 사진 폴더 경로")
    gallery_dir = right.text_input("원본 사진 폴더 경로")
    if st.button("검사하기", type="primary", disabled=not (query_dir and gallery_dir)):
        try:
            queries, gallery = ins.list_images(query_dir), ins.list_images(gallery_dir)
            with st.spinner(f"합성 {len(queries)}장 × 원본 {len(gallery)}장을 검색하는 중입니다..."):
                st.session_state[state_key] = ins.score_search(queries, gallery, get_models(), config["image_size"])
        except (FileNotFoundError, ValueError) as err:
            st.session_state.pop(state_key, None)
            st.error(str(err))

# ---- 결과: 점수는 저장해 두고 판정만 다시 하므로 슬라이더를 움직이면 바로 바뀐다 ----
scores = st.session_state.get(state_key)
if scores:
    rows = ins.judge_rows(scores, thresholds, version)
    st.subheader("판정 결과")
    if mode == ins.MODE_PAIR:
        row = rows[0]
        SHOW[row["verdict"]](f"**{ins.VERDICT_NAMES[row['verdict']]}**  \n{ins.VERDICT_NOTES[row['verdict']]}")
    else:
        for col, verdict in zip(st.columns(len(ins.VERDICT_NAMES)), ins.VERDICT_NAMES):
            # 판정 이름이 길어 잘리지 않도록 metric 대신 글자로 표시
            col.markdown(f"### {sum(r['verdict'] == verdict for r in rows)}건\n\n{ins.VERDICT_NAMES[verdict]}")

    # 계산하지 못한 점수는 ins.format_score가 '-'로 표시한다
    table = pd.DataFrame([{
        "합성": r["query"],
        "원본": r["reference"] or "-",
        "SSIM": ins.format_score(r[f"ssim_{version}"]),
        "1−LPIPS": ins.format_score(r[f"lpips_sim_{version}"]),
        "신원 유사도": ins.format_score(r["identity"]),
        "판정": ins.VERDICT_NAMES[r["verdict"]],
    } for r in rows])
    st.dataframe(table, width="stretch", hide_index=True)

    st.download_button("검사 보고서 내려받기 (HTML)", ins.build_report(rows, thresholds, mode, version, model),
                       file_name="inspection_report.html", mime="text/html")
