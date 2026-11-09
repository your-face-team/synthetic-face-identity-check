"""이미 계산한 외형 점수를 읽고 정리한다. 사진이나 신원 모델은 사용하지 않는다."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import json
import math
import posixpath
from statistics import median
from typing import Any, Iterable


MAX_JSON_BYTES = 10 * 1024 * 1024
MAX_ROWS = 10_000
PAIR_TYPE_NAMES = {
    "within_group_condition_change": "같은 그룹 · 조건 변경",
    "cross_group_same_condition": "다른 그룹 · 같은 조건",
}
STATUS_NAMES = {"ok": "계산 완료", "not_calculated": "미계산", "error": "계산 실패"}
SCOPE_NOTE = "외형 점수를 보여주는 시연 자료이며, 동일인 여부나 개인정보 안전성을 판정하지 않습니다."
COMPARISON_NOTE = "SSIM은 SSIM끼리, 1−LPIPS는 1−LPIPS끼리 비교합니다. 두 지표의 숫자 크기를 서로 비교하지 않습니다."
DESCRIPTIVE_NOTE = (
    "사진을 여러 쌍에서 반복 사용했으며, 그룹은 사용자가 정한 표기입니다. "
    "유형별 촬영 조건 구성도 다를 수 있으므로 요약값은 이 자료의 기술통계로만 해석합니다. "
    "독립 표본을 가정한 쌍 단위 부트스트랩 신뢰구간은 산출하지 않습니다."
)


class AppearanceDataError(ValueError):
    """시연 결과 파일의 형식이나 값이 올바르지 않을 때 발생한다."""


@dataclass(frozen=True)
class AppearanceResults:
    rows: tuple[dict[str, Any], ...]
    metadata: dict[str, Any]
    source_format: str


def _text(value: Any, label: str, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise AppearanceDataError(f"{label}: 비어 있지 않은 문자열이 필요합니다.")
    if len(value) > 4096 or any(ord(c) < 32 for c in value):
        raise AppearanceDataError(f"{label}: 문자열이 너무 길거나 제어 문자가 있습니다.")
    return value


def _score(value: Any, label: str) -> float:
    # bool도 int의 하위형이므로 따로 제외한다. 1−LPIPS의 음수는 유효하다.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AppearanceDataError(f"{label}: 유한한 숫자가 필요합니다.")
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise AppearanceDataError(f"{label}: 유한한 숫자가 필요합니다.") from None
    if not math.isfinite(result):
        raise AppearanceDataError(f"{label}: NaN이나 무한대는 사용할 수 없습니다.")
    return result


def _error_text(value: Any, label: str) -> str | None:
    """예외의 여러 줄 설명은 표시용 한 줄로 줄인다. 경로·ID 검증에는 쓰지 않는다."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise AppearanceDataError(f"{label}: 문자열 또는 null이 필요합니다.")
    normalized = " ".join("".join(" " if ord(char) < 32 or ord(char) == 127 else char
                                  for char in value).split())
    return normalized[:4096] or None


def _reject_constant(value: str) -> None:
    raise AppearanceDataError(f"JSON에 유효하지 않은 숫자 {value}가 있습니다.")


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in items:
        if key in result:
            raise AppearanceDataError(f"JSON에 중복된 항목 이름이 있습니다: {key}")
        result[key] = value
    return result


def _load_payload(payload: bytes | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(payload, bytes):
        if len(payload) > MAX_JSON_BYTES:
            raise AppearanceDataError("결과 파일은 10MB 이하로 올려 주세요.")
        try:
            payload = payload.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise AppearanceDataError("UTF-8 형식의 JSON 결과 파일이 필요합니다.") from None
    if isinstance(payload, str):
        try:
            byte_count = len(payload.encode("utf-8"))
        except UnicodeEncodeError:
            raise AppearanceDataError("UTF-8 형식의 JSON 결과 파일이 필요합니다.") from None
        if byte_count > MAX_JSON_BYTES:
            raise AppearanceDataError("결과 파일은 10MB 이하로 올려 주세요.")
        try:
            payload = json.loads(payload, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
        except AppearanceDataError:
            raise
        except (ValueError, RecursionError):
            raise AppearanceDataError("JSON 형식을 읽을 수 없습니다. 결과 파일을 확인해 주세요.") from None
    if not isinstance(payload, dict):
        raise AppearanceDataError("결과 파일의 최상위에는 JSON 객체가 필요합니다.")
    return payload


def _pair_key(left: str, right: str) -> tuple[str, str]:
    # 경로를 열지 않고 표현만 정리하여 순서를 바꾼 중복 비교도 찾는다.
    return tuple(sorted(posixpath.normpath(p.replace("\\", "/")) for p in (left, right)))


def parse_results(payload: bytes | str | dict[str, Any]) -> AppearanceResults:
    """기존 Colab rows와 통합 pairs를 같은 외형 결과 형식으로 읽는다."""
    source = _load_payload(payload)
    if "pairs" in source and "rows" in source:
        raise AppearanceDataError("pairs와 rows 중 하나만 포함한 결과 파일이 필요합니다.")
    source_format = "pairs" if "pairs" in source else "rows"
    raw_rows = source.get(source_format)
    if not isinstance(raw_rows, list) or not raw_rows:
        raise AppearanceDataError("비교 결과 rows 또는 pairs가 비어 있거나 없습니다.")
    if len(raw_rows) > MAX_ROWS:
        raise AppearanceDataError("한 번에 10,000쌍 이하의 결과를 사용해 주세요.")

    rows, seen_ids, seen_pairs = [], set(), set()
    for index, raw in enumerate(raw_rows, start=1):
        prefix = f"{index}번째 비교"
        if not isinstance(raw, dict):
            raise AppearanceDataError(f"{prefix}: JSON 객체가 필요합니다.")
        pair_id = _text(raw.get("pair_id"), f"{prefix} pair_id")
        if pair_id in seen_ids:
            raise AppearanceDataError(f"중복된 비교 번호입니다: {pair_id}")
        seen_ids.add(pair_id)

        # 이전 18쌍 결과는 group/condition/baseline_image 이름을 사용한다.
        legacy = "baseline_image" in raw or "comparison_image" in raw
        if legacy:
            values = {
                "left_group": raw.get("group"), "right_group": raw.get("group"),
                "left_condition": "기준", "right_condition": raw.get("condition"),
                "left_image": raw.get("baseline_image"), "right_image": raw.get("comparison_image"),
            }
        else:
            values = {key: raw.get(key) for key in (
                "left_group", "right_group", "left_condition", "right_condition", "left_image", "right_image"
            )}
        row = {key: _text(value, f"{prefix} {key}") for key, value in values.items()}
        pair_key = _pair_key(row["left_image"], row["right_image"])
        if pair_key in seen_pairs:
            raise AppearanceDataError(f"같은 파일 쌍이 중복되어 있습니다: {pair_id}")
        seen_pairs.add(pair_key)

        pair_type = raw.get("pair_type")
        if pair_type is None:
            pair_type = ("within_group_condition_change" if row["left_group"] == row["right_group"]
                         else "cross_group_same_condition")
        row.update(pair_id=pair_id, pair_type=_text(pair_type, f"{prefix} pair_type"))
        status = raw.get("status")
        if not isinstance(status, str) or status not in STATUS_NAMES:
            raise AppearanceDataError(f"{prefix}: status는 ok, not_calculated, error 중 하나여야 합니다.")
        for metric in ("ssim", "lpips_similarity"):
            if metric not in raw:
                raise AppearanceDataError(f"{prefix}: {metric} 항목이 없습니다.")
            if status == "ok":
                row[metric] = _score(raw[metric], f"{prefix} {metric}")
            elif raw[metric] is not None:
                raise AppearanceDataError(f"{prefix}: 미계산·실패 결과의 점수는 null이어야 합니다.")
            else:
                row[metric] = None
        row["status"] = status
        # 알려진 출처 항목만 보존한다. 신원 점수 등 다른 항목은 내보내지 않는다.
        for key in ("source_pair_id", "score_origin", "score_source_file", "score_created_at",
                    "confounders_note"):
            if key in raw:
                row[key] = _text(raw[key], f"{prefix} {key}", optional=True)
        if "error" in raw:
            row["error"] = _error_text(raw["error"], f"{prefix} error")
        for key in ("source_input_hashes_verified", "new_score_calculation_performed"):
            if key in raw:
                if not isinstance(raw[key], bool):
                    raise AppearanceDataError(f"{prefix}: {key}에는 true 또는 false가 필요합니다.")
                row[key] = raw[key]
        rows.append(row)

    metadata_keys = (
        "runtime", "device", "created_at", "python", "platform", "versions", "seed", "threads",
        "metrics_sha256", "input_manifest_sha256", "input_sha256", "input_hashes", "preprocessing",
        "input_size", "color_mode", "input_format", "lpips_network", "purpose", "conditions_note",
        "compatibility_note", "automatic_face_alignment_performed", "new_scores_calculated", "path_base",
        "input_variant", "alignment_method", "detector", "alignment_summary", "aligned_images_saved",
        "descriptive_statistics_policy", "opencv_distribution",
    )
    nested_metadata = source.get("metadata", {})
    if not isinstance(nested_metadata, dict):
        raise AppearanceDataError("metadata는 JSON 객체여야 합니다.")
    metadata = {key: source.get(key, nested_metadata.get(key)) for key in metadata_keys
                if key in source or key in nested_metadata}
    if "aligned_images_saved" in metadata and not isinstance(metadata["aligned_images_saved"], bool):
        raise AppearanceDataError("aligned_images_saved에는 true 또는 false가 필요합니다.")
    if "alignment_summary" in metadata:
        alignment = metadata["alignment_summary"]
        if not isinstance(alignment, dict):
            raise AppearanceDataError("alignment_summary는 JSON 객체여야 합니다.")
        for key in ("total", "ok", "error", "retried"):
            value = alignment.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise AppearanceDataError(f"alignment_summary의 {key}에는 0 이상의 정수가 필요합니다.")
        if alignment["ok"] + alignment["error"] != alignment["total"] or alignment["retried"] > alignment["total"]:
            raise AppearanceDataError("정렬 성공·실패·재시도 수와 전체 사진 수가 일치하지 않습니다.")
    try:
        json.dumps(metadata, allow_nan=False)
    except (ValueError, TypeError, RecursionError):
        raise AppearanceDataError("실행 환경·출처 정보에 유효하지 않은 값이 있습니다.") from None
    return AppearanceResults(tuple(rows), metadata, source_format)


def input_variant_label(metadata: dict[str, Any]) -> str:
    """명시된 버전을 우선 표시하고, 근거 없는 정렬 여부는 추정하지 않는다."""
    variant = metadata.get("input_variant")
    if variant == "face_aligned_112":
        return "얼굴 5점 정렬 크롭 ·112×112"
    if variant == "center_square_112":
        return "중앙 정사각 크롭 ·112×112"
    preprocessing = metadata.get("preprocessing")
    if variant is None and metadata.get("automatic_face_alignment_performed") is False and isinstance(preprocessing, str):
        compact = "".join(preprocessing.split())
        if "중앙정사각" in compact:
            return "중앙 정사각 크롭 ·112×112"
    return "입력 버전 미기재"


def result_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    rows = list(rows)
    return {"total": len(rows), **{status: sum(row["status"] == status for row in rows)
                                 for status in STATUS_NAMES}}


def sample_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    rows = list(rows)
    return {
        "groups": len({row[key] for row in rows for key in ("left_group", "right_group")}),
        "images": len({posixpath.normpath(row[key].replace("\\", "/"))
                       for row in rows for key in ("left_image", "right_image")}),
    }


def condition_label(row: dict[str, Any]) -> str:
    left, right = row["left_condition"], row["right_condition"]
    return left if left == right else f"{left} → {right}"


def filter_rows(rows: Iterable[dict[str, Any]], *, pair_types: Iterable[str] | None = None,
                conditions: Iterable[str] | None = None) -> list[dict[str, Any]]:
    types = set(pair_types) if pair_types is not None else None
    selected_conditions = set(conditions) if conditions is not None else None
    return [row for row in rows if (types is None or row["pair_type"] in types)
            and (selected_conditions is None or condition_label(row) in selected_conditions)]


def summarize_rows(rows: Iterable[dict[str, Any]], by: str = "pair_type") -> list[dict[str, Any]]:
    """완료된 비교의 n·중앙값·범위를 계산한다. 추론 통계는 계산하지 않는다."""
    if by not in ("pair_type", "condition"):
        raise ValueError("요약 항목은 pair_type 또는 condition이어야 합니다.")
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        label = row["pair_type"] if by == "pair_type" else condition_label(row)
        groups.setdefault(label, []).append(row)
    result = []
    for label, group in sorted(groups.items()):
        done = [row for row in group if row["status"] == "ok"]
        summary = {"group": label, "total": len(group), "n": len(done)}
        for metric in ("ssim", "lpips_similarity"):
            values = [row[metric] for row in done]
            summary[f"{metric}_median"] = median(values) if values else None
            summary[f"{metric}_min"] = min(values) if values else None
            summary[f"{metric}_max"] = max(values) if values else None
        result.append(summary)
    return result


def format_score(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def export_json(results: AppearanceResults) -> str:
    """숫자·파일명·출처만 내보낸다. 원본 파일과 모델에는 접근하지 않는다."""
    return json.dumps({
        "schema_version": "appearance-demo-v1", "presentation_scope": SCOPE_NOTE,
        "presentation_threshold_applied": False, "counts": result_counts(results.rows),
        "metadata": results.metadata, "rows": list(results.rows),
    }, ensure_ascii=False, indent=2, allow_nan=False)


def build_html_report(results: AppearanceResults) -> str:
    """업로드 내용은 모두 이스케이프하며 사진·스크립트 없이 보고서를 만든다."""
    counts, sample = result_counts(results.rows), sample_counts(results.rows)

    def cell(value: Any) -> str:
        return f"<td>{escape(str(value), quote=True)}</td>"

    def table(headers: list[str], values: Iterable[Iterable[Any]]) -> str:
        head = "".join(f"<th>{escape(header)}</th>" for header in headers)
        body = "".join("<tr>" + "".join(cell(value) for value in row) + "</tr>" for row in values)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    detail = table(["비교 번호", "유형", "조건", "왼쪽 파일", "오른쪽 파일", "상태", "SSIM", "1−LPIPS", "출처·메모"], (
        [row["pair_id"], PAIR_TYPE_NAMES.get(row["pair_type"], row["pair_type"]), condition_label(row),
         row["left_image"], row["right_image"], STATUS_NAMES[row["status"]], format_score(row["ssim"]),
         format_score(row["lpips_similarity"]), " / ".join(str(row[key]) for key in
             ("score_origin", "score_source_file", "confounders_note", "error") if row.get(key))]
        for row in results.rows
    ))
    summaries = []
    for by, title in (("pair_type", "유형별 요약"), ("condition", "조건별 요약")):
        summary_table = table(["구분", "전체 쌍", "완료 n", "SSIM 중앙값", "SSIM 범위", "1−LPIPS 중앙값", "1−LPIPS 범위"], (
            [PAIR_TYPE_NAMES.get(item["group"], item["group"]) if by == "pair_type" else item["group"],
             item["total"], item["n"], format_score(item["ssim_median"]),
             f"{format_score(item['ssim_min'])} ~ {format_score(item['ssim_max'])}",
             format_score(item["lpips_similarity_median"]),
             f"{format_score(item['lpips_similarity_min'])} ~ {format_score(item['lpips_similarity_max'])}"]
            for item in summarize_rows(results.rows, by)
        ))
        summaries.append(f"<h2>{title}</h2>{summary_table}")
    metadata = escape(json.dumps(results.metadata, ensure_ascii=False, indent=2), quote=True)
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>외형 점수 시연 보고서</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1200px;margin:36px auto;padding:0 20px;color:#172033}}
h1{{font-size:26px}}h2{{margin-top:32px;font-size:20px}}p{{line-height:1.7}}.note{{background:#eef3f8;padding:14px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border:1px solid #ccd3db;padding:9px;text-align:left;overflow-wrap:anywhere}}
th{{background:#eef1f5}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f7f9;padding:14px}}</style>
</head><body><h1>외형 점수 시연 보고서</h1>
<p class="note">{escape(SCOPE_NOTE)}</p>
<p><strong>입력 버전: {escape(input_variant_label(results.metadata))}</strong></p>
<p>전체 {counts['total']}쌍 · 계산 완료 {counts['ok']}쌍 · 미계산 {counts['not_calculated']}쌍 · 계산 실패 {counts['error']}쌍<br>
사용자 표기 {sample['groups']}개 그룹 · 고유 파일명 {sample['images']}개</p>
<p>{escape(COMPARISON_NOTE)}<br>{escape(DESCRIPTIVE_NOTE)} 미계산·실패 점수는 중앙값과 범위에서 제외했습니다.</p>
<h2>전체 비교 결과</h2>{detail}{''.join(summaries)}<h2>실행 환경과 출처</h2><pre>{metadata}</pre>
</body></html>"""
