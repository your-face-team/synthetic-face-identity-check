"""기존에 계산한 외형 결과를 발표 화면에 연결한다. 이미지를 읽지 않는다."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src import appearance_demo as demo


def _result_table(rows):
    """제공 외형 결과를 파일명·상태·점수·출처가 있는 표시용 표로 만든다."""
    return pd.DataFrame([{
        "비교 번호": row["pair_id"], "유형": demo.PAIR_TYPE_NAMES.get(row["pair_type"], row["pair_type"]),
        "조건": demo.condition_label(row), "왼쪽 그룹": row["left_group"], "오른쪽 그룹": row["right_group"],
        "왼쪽 파일": row["left_image"], "오른쪽 파일": row["right_image"],
        "상태": demo.STATUS_NAMES[row["status"]], "SSIM": demo.format_score(row["ssim"]),
        "1−LPIPS": demo.format_score(row["lpips_similarity"]),
        "점수 출처": row.get("score_origin") or "기재 없음", "메모": row.get("confounders_note") or "",
    } for row in rows])


def _summary_table(rows, by):
    """제공 외형 결과의 유형별 또는 조건별 요약을 표시용 표로 만든다."""
    return pd.DataFrame([{
        "구분": demo.PAIR_TYPE_NAMES.get(item["group"], item["group"]) if by == "pair_type" else item["group"],
        "전체 쌍": item["total"], "완료 n": item["n"],
        "SSIM 중앙값": demo.format_score(item["ssim_median"]),
        "SSIM 범위": f"{demo.format_score(item['ssim_min'])} ~ {demo.format_score(item['ssim_max'])}",
        "1−LPIPS 중앙값": demo.format_score(item["lpips_similarity_median"]),
        "1−LPIPS 범위": f"{demo.format_score(item['lpips_similarity_min'])} ~ {demo.format_score(item['lpips_similarity_max'])}",
    } for item in demo.summarize_rows(rows, by)])


def _render_angle_baseline_comparison(rows):
    """선택 필터를 적용하기 전 자료에서 두 조건의 모든 조합을 비교한다."""
    comparison = demo.angle_baseline_comparison(rows)
    st.subheader("각도 변화와 다른 라벨 정면의 전체 조건 비교")
    st.caption(comparison["scope_note"])
    st.caption(f"업로드한 전체 {len(rows)}쌍 중 지정 조건 {comparison['selected_count']}쌍. "
               f"필요한 조합: 같은 라벨 기준↔각도 {comparison['expected_within_count']}쌍 · "
               f"다른 라벨 기준↔기준 {comparison['expected_cross_count']}쌍. 선택 필터와 관계없이 집계합니다.")
    if comparison["comparable"]:
        if comparison["all_lower"]:
            st.success("이 조건의 모든 각도 변화 쌍이 다른 라벨 정면 쌍보다 1−LPIPS가 낮습니다.")
        else:
            st.info("이 자료에서는 모든 각도 변화 쌍의 1−LPIPS가 낮다는 주장이 성립하지 않습니다.")
        st.caption(f"점수 순서 대조 {comparison['lower_comparison_count']}/{comparison['evaluated_comparison_count']}회. "
                   "대조 횟수는 독립 표본 수가 아닙니다. 동일인 판별·유출 탐지 비율로 해석하지 않습니다.")
    else:
        st.warning("누락·미계산·계산 실패 또는 구성 불일치가 있어 전체 순서 판단을 보류합니다.")
        st.text("\n".join(comparison["issues"]))
    summaries = []
    plot_rows = []
    for key, title in (("within", "같은 라벨 · 기준↔각도"), ("cross", "다른 라벨 · 기준↔기준")):
        summary = comparison[f"{key}_summary"]
        score = summary["lpips_similarity"]
        summaries.append({"비교 조건": title, "전체 쌍": summary["total"], "계산 완료": summary["ok"],
                          "1−LPIPS 중앙값": demo.format_score(score["median"]),
                          "1−LPIPS 범위": f"{demo.format_score(score['min'])} ~ {demo.format_score(score['max'])}"})
        plot_rows.extend({"비교 번호": row["pair_id"], "비교 조건": title,
                          "1−LPIPS": row["lpips_similarity"]}
                         for row in comparison[f"{key}_rows"] if row["status"] == "ok")
    st.dataframe(pd.DataFrame(summaries), width="stretch", hide_index=True)
    if plot_rows:
        st.scatter_chart(pd.DataFrame(plot_rows), x="1−LPIPS", y="비교 조건", color="비교 조건", height=230)
    with st.expander("해당 조건의 모든 쌍과 점수"):
        st.dataframe(_result_table(comparison["within_rows"] + comparison["cross_rows"]),
                     width="stretch", hide_index=True)
    st.caption("1−LPIPS의 순서만 대조합니다. SSIM에도 같은 결론을 자동 적용하지 않습니다. "
               "기존 49쌍의 전체 결과와 분포를 함께 확인하세요.")


def render_appearance_demo():
    """검사 앱이 페이지 설정을 한 뒤 호출하는 외형 결과 전용 화면."""
    source = st.radio("자료 종류", ["기존 외형 결과", "담당자 제공 통합 결과"], key="demo_result_source")
    if source == "담당자 제공 통합 결과":
        from tools.provided_demo_ui import render_provided_demo
        render_provided_demo()
        return
    st.title("우리 사진 · 외형 점수 시연")
    st.caption(demo.SCOPE_NOTE)
    uploaded = st.file_uploader("계산 결과 JSON 선택", type=["json"], key="appearance_demo_json",
                                help="기존 18쌍 결과 또는 전체 49쌍 결과 파일을 선택하세요. 사진은 올리지 않습니다.")
    if uploaded is None:
        st.info("Colab에서 내려받은 결과 JSON을 선택하면 계산 현황과 쌍별 점수가 표시됩니다.")
        st.markdown("**확인할 내용**\n\n- 촬영 조건이 달라졌을 때 외형 점수가 어떻게 변했는지\n"
                    "- 같은 지표에서 사용자 그룹별 비교 결과가 어떻게 분포하는지\n"
                    "- 미계산 결과를 제외하고 실제로 계산된 쌍이 몇 개인지")
        st.caption("기존 18쌍 결과만 올리면 18쌍만 표시됩니다. 통합 49쌍 파일에 미계산 31쌍이 있으면 완료로 세지 않습니다.")
        return
    try:
        results = demo.parse_results(uploaded.getvalue())
    except demo.AppearanceDataError as error:
        st.error(str(error))
        return

    st.info(f"입력 버전: {demo.input_variant_label(results.metadata)}")
    alignment = results.metadata.get("alignment_summary")
    if alignment is not None:
        st.caption(f"정렬 대상 {alignment['total']}장 · 성공 {alignment['ok']}장 · "
                   f"실패 {alignment['error']}장 · 재시도 {alignment['retried']}장")
    if results.metadata.get("input_variant") == "face_aligned_112" and results.metadata.get("detector"):
        st.caption("기존 통합 검사의 buffalo_l과 다른 검출·정렬 방식입니다. 두 입력 버전의 점수를 섞어 해석하지 않습니다.")
    if results.metadata.get("aligned_images_saved") is False:
        st.caption("정렬 사진 파일은 저장하지 않고 계산에만 사용했습니다.")

    counts, sample = demo.result_counts(results.rows), demo.sample_counts(results.rows)
    for column, label, key in zip(st.columns(4), ("전체 비교", "계산 완료", "미계산", "계산 실패"),
                                  ("total", "ok", "not_calculated", "error")):
        column.metric(label, f"{counts[key]}쌍")
    st.caption(f"사용자 표기 {sample['groups']}개 그룹 · 고유 파일명 {sample['images']}개. "
               "같은 사진을 여러 비교에서 사용하므로 전체 쌍 수는 독립적인 표본 수가 아닙니다.")
    if counts["not_calculated"] or counts["error"]:
        st.info("미계산·실패 점수는 빈칸으로 남기며, 중앙값과 범위 계산에서 제외합니다.")
    st.caption(demo.COMPARISON_NOTE)

    _render_angle_baseline_comparison(results.rows)

    st.subheader("비교할 쌍 고르기")
    all_types = sorted({row["pair_type"] for row in results.rows})
    all_conditions = sorted({demo.condition_label(row) for row in results.rows})
    left, right = st.columns(2)
    selected_types = left.multiselect("비교 유형", all_types, default=all_types,
                                      format_func=lambda item: demo.PAIR_TYPE_NAMES.get(item, item),
                                      key="appearance_demo_types")
    selected_conditions = right.multiselect("촬영 조건", all_conditions, default=all_conditions,
                                            key="appearance_demo_conditions")
    visible = demo.filter_rows(results.rows, pair_types=selected_types, conditions=selected_conditions)
    st.caption(f"선택한 조건: {len(visible)}쌍 / 전체 {len(results.rows)}쌍")
    if visible:
        selected_id = st.selectbox("비교 번호", [row["pair_id"] for row in visible], key="appearance_demo_pair")
        row = next(row for row in visible if row["pair_id"] == selected_id)
        left, right = st.columns(2)
        left.text(f"왼쪽: {row['left_image']}\n그룹 {row['left_group']} · {row['left_condition']}")
        right.text(f"오른쪽: {row['right_image']}\n그룹 {row['right_group']} · {row['right_condition']}")
        left, right = st.columns(2)
        left.metric("SSIM", demo.format_score(row["ssim"]))
        right.metric("1−LPIPS", demo.format_score(row["lpips_similarity"]))
        st.caption(f"상태: {demo.STATUS_NAMES[row['status']]} · "
                   f"유형: {demo.PAIR_TYPE_NAMES.get(row['pair_type'], row['pair_type'])}")
        if row.get("confounders_note"):
            st.text(row["confounders_note"])
        if row.get("error"):
            st.text(f"계산 실패 사유: {row['error']}")
        st.dataframe(_result_table(visible), width="stretch", hide_index=True)

        st.subheader("선택한 결과의 요약")
        st.caption(demo.DESCRIPTIVE_NOTE)
        types_tab, conditions_tab = st.tabs(["유형별", "조건별"])
        with types_tab:
            st.dataframe(_summary_table(visible, "pair_type"), width="stretch", hide_index=True)
        with conditions_tab:
            st.dataframe(_summary_table(visible, "condition"), width="stretch", hide_index=True)
    else:
        st.info("선택한 조건에 해당하는 비교가 없습니다. 필터를 다시 선택해 주세요.")

    with st.expander("전체 결과와 출처 확인"):
        st.dataframe(_result_table(results.rows), width="stretch", hide_index=True)
        st.text(json.dumps(results.metadata, ensure_ascii=False, indent=2) if results.metadata else "출처 정보 기재 없음")

    st.subheader("전체 결과 내려받기")
    st.caption("필터와 관계없이 전체 비교를 내보냅니다. 보고서에는 파일명과 점수만 포함됩니다.")
    left, right = st.columns(2)
    left.download_button("결과 JSON", demo.export_json(results), file_name="appearance_demo_results.json",
                         mime="application/json", key="appearance_demo_download_json")
    right.download_button("외형 시연 보고서 HTML", demo.build_html_report(results),
                          file_name="appearance_demo_report.html", mime="text/html",
                          key="appearance_demo_download_html")
