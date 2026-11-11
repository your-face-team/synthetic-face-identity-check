"""담당자가 이미 계산해 제공한 숫자만 표시한다. 사진·모델·판정 함수는 사용하지 않는다."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import provided_demo_report as provided


SOURCE_FIELDS = {
    "author": "제공자", "source_url": "제공 문서", "pr_url": "관련 PR",
    "source_commit": "제공 코드 커밋", "reported_run_id": "제공 실행 번호",
    "reported_at": "제공 실행 시각", "model": "제공 모델 정보",
    "preprocessing": "제공 전처리 정보", "runtime": "제공 실행 환경",
    "precision_note": "제공 수치의 정밀도",
}
METRICS = ("제공 신원 점수", "제공 SSIM", "제공 1−LPIPS")


def _render_provided_rows(report, kind):
    """제공된 상세 행을 두 분류로 나누어 표시한다. 새 집계·임계값 비교는 하지 않는다."""
    records = provided.detail_table(report, kind=kind)
    if not records:
        st.info("이 분류의 개별 행은 제공되지 않았습니다.")
        return
    frame = pd.DataFrame(records)
    st.dataframe(frame, width="stretch", hide_index=True)
    st.caption("제공된 개별 행만 표시합니다. 이 표의 행 수를 전체 비교 쌍 수로 해석하지 않습니다.")

    metric = st.selectbox("그래프에 표시할 제공 수치", list(METRICS), key=f"provided_metric_{kind}")
    if metric not in frame.columns:
        st.info("선택한 수치의 열이 제공되지 않았습니다.")
        return
    # 그래프에는 같은 JSON의 숫자를 그대로 옮긴다. 빈칸을 0으로 채우지 않는다.
    graph = frame[[metric]].copy()
    graph["제공 행"] = [str(index + 1) for index in range(len(graph))]
    graph = graph.dropna(subset=[metric])
    if graph.empty:
        st.info("선택한 수치가 모두 미제공이므로 그래프를 그리지 않습니다.")
        return
    st.bar_chart(graph, x="제공 행", y=metric, height=260)
    st.caption("막대는 위 표의 행 번호에 해당하는 제공 값입니다. 기준 초과 여부를 새로 계산하지 않습니다.")


def render_provided_demo():
    """제공 보고서를 외형 전용 결과와 분리된 화면에서 읽는다."""
    st.title("우리 사진 · 담당자 제공 통합 결과")
    st.caption(provided.SCOPE_NOTE)
    uploaded = st.file_uploader(
        "담당자 제공 결과 JSON 선택", type=["json"], key="provided_demo_json",
        help="이미 계산된 수치와 출처를 담은 JSON만 받습니다. 사진이나 원본 CSV는 올리지 않습니다.",
    )
    if uploaded is None:
        st.info("담당자가 제공한 결과 JSON을 선택하면 원문 집계와 개별 행을 표시합니다.")
        st.caption("기존 외형 결과와 합치거나 얼굴 점수·판정을 새로 계산하지 않습니다.")
        return
    try:
        report = provided.parse_report(uploaded.getvalue())
    except ValueError as error:
        st.error(f"제공 결과를 읽을 수 없습니다: {error}")
        return

    data = report.data
    source = data["provenance"]
    st.subheader("제공 자료의 출처")
    st.dataframe(pd.DataFrame([
        {"항목": title, "제공 내용": source.get(key) if source.get(key) is not None else "미기재"}
        for key, title in SOURCE_FIELDS.items()
    ]), width="stretch", hide_index=True)
    if not source["raw_files_received"]:
        st.warning("원본 CSV 미수신: 제공 문서의 수치를 옮겨 표시한 상태이며, 원본 전체 행과 직접 대조한 결과가 아닙니다.")
    else:
        st.caption("제공 메타정보에는 원본 파일을 수신했다고 표시되어 있습니다. 이 화면은 원본 CSV를 읽거나 재검증하지 않습니다.")
    st.warning(provided.LABEL_CONFLICT_NOTE)
    st.caption(provided.COVERAGE_NOTE)

    st.subheader("제공된 전체 계산 현황")
    totals = data["reported_totals"]
    for column, key, title, unit in zip(st.columns(5),
                                      ("participants", "images", "pairs", "successful_pairs", "failed_pairs"),
                                      ("제공 참여자 수", "제공 사진 수", "제공 전체 쌍", "제공 성공 쌍", "제공 실패 쌍"),
                                      ("명", "장", "쌍", "쌍", "쌍")):
        column.metric(title, f"{totals[key]}{unit}")

    st.subheader("제공된 요약")
    st.dataframe(pd.DataFrame(provided.summary_table(report)), width="stretch", hide_index=True)
    st.subheader("제공된 조건별 결과")
    st.dataframe(pd.DataFrame(provided.condition_table(report)), width="stretch", hide_index=True)

    st.subheader("제공된 개별 행과 점수")
    within_tab, cross_tab = st.tabs(["같은 그룹 제공 행", "다른 그룹 제공 행"])
    with within_tab:
        _render_provided_rows(report, "within")
    with cross_tab:
        st.caption("다른 그룹의 확인 대상은 같은 그룹의 사각지대 후보와 별도로 해석합니다.")
        _render_provided_rows(report, "cross")

    with st.expander("제공 기준값과 검토 메모"):
        thresholds = data["reported_thresholds"]
        st.dataframe(pd.DataFrame([
            {"항목": title, "제공 값": thresholds[key]}
            for key, title in (("identity", "신원 기준"), ("ssim", "SSIM 기준"),
                               ("lpips_similarity", "1−LPIPS 기준"))
        ]), width="stretch", hide_index=True)
        st.text(thresholds["source_note"])
        st.caption("기준값도 제공 문서의 기록이며 현재 화면에서 새 점수나 판정을 산출하는 데 사용하지 않습니다.")
        for note in data["review_notes"]:
            st.text(note)

    st.subheader("제공 자료 내려받기")
    st.caption("이미 제공된 수치와 출처를 내려받습니다. 사진·임베딩은 포함하지 않습니다.")
    left, right = st.columns(2)
    left.download_button("제공 결과 JSON", provided.export_json(report), file_name="provided_demo_results.json",
                         mime="application/json", key="provided_demo_download_json")
    right.download_button("제공 결과 보고서 HTML", provided.build_html_report(report),
                          file_name="provided_demo_report.html", mime="text/html",
                          key="provided_demo_download_html")
