"""담당자가 제공한 수치·판정을 표시한다. 사진·모델·판정 계산은 사용하지 않는다."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from html import escape
import json
import math
from typing import Any


SCOPE_NOTE = "계산 담당자가 제공한 수치와 판정을 출처와 함께 표시합니다. 이 도구는 점수를 계산하거나 임계값으로 재판정하지 않습니다."
LABEL_CONFLICT_NOTE = ("다른 그룹에서 보고된 경고는 정답 라벨과 충돌하는 기준 초과(확인 대상)이며, "
                       "같은 그룹의 사각지대 후보와 합산하지 않습니다.")
COVERAGE_NOTE = ("담당자 제공 전체 요약과 아래에 제공된 상세 행의 수는 구분합니다. "
                 "미제공 교차 쌍의 수치를 복원하지 않으며, 전체 교차 수치가 없으면 전체 그래프를 만들 수 없습니다.")
MAX_BYTES = 10 * 1024 * 1024
MAX_ROWS = 10_000


class ProvidedReportError(ValueError):
    """제공 결과의 형식 또는 집계 수가 올바르지 않다."""


@dataclass(frozen=True)
class ProvidedReport:
    data: dict[str, Any]


def _object(value, required, label, optional=()):
    """객체의 필수 항목과 허용 항목을 확인한다."""
    if not isinstance(value, dict):
        raise ProvidedReportError(f"{label}: 객체가 필요합니다.")
    required = set(required.split())
    allowed = required | set(optional)
    if not required <= value.keys() or not value.keys() <= allowed:
        raise ProvidedReportError(f"{label}: 필수 항목 누락 또는 허용하지 않은 항목이 있습니다.")
    return value


def _text(value, label):
    """비어 있지 않은 표시 문자열의 길이와 제어 문자를 확인한다."""
    if (not isinstance(value, str) or not value.strip() or len(value) > 8192
            or any(ord(char) < 32 and char not in "\n\t" for char in value)):
        raise ProvidedReportError(f"{label}: 비어 있지 않은 문자열이 필요합니다.")
    return value


def _count(value, label):
    """불리언을 제외한 0 이상의 제공 정수만 허용한다."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProvidedReportError(f"{label}: 0 이상의 정수가 필요합니다.")
    return value


def _number(value, label, nullable=False):
    """유한한 제공 숫자를 확인하고 허용된 누락값은 보존한다."""
    if nullable and value is None:
        return None
    try:
        valid = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
    except (OverflowError, ValueError):
        valid = False
    if not valid:
        raise ProvidedReportError(f"{label}: 유한한 숫자가 필요합니다.")
    return value


def _unique_object(items):
    """중복 키를 거부하며 제공 JSON 객체를 복원한다."""
    result = {}
    for key, value in items:
        if key in result:
            raise ProvidedReportError("JSON 객체에 중복 항목이 있습니다.")
        result[key] = value
    return result


def parse_report(payload: bytes | str | dict) -> ProvidedReport:
    """제공값의 형식·중복·집계 합만 확인한다. 제공 판정은 다시 계산하지 않는다."""
    if isinstance(payload, bytes):
        if len(payload) > MAX_BYTES:
            raise ProvidedReportError("파일은 10MB 이하여야 합니다.")
        try:
            payload = payload.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ProvidedReportError("UTF-8 JSON이 필요합니다.") from error
    if isinstance(payload, str):
        try:
            if len(payload.encode("utf-8")) > MAX_BYTES:
                raise ProvidedReportError("파일은 10MB 이하여야 합니다.")
            payload = json.loads(payload, object_pairs_hook=_unique_object)
        except (ValueError, UnicodeError, RecursionError) as error:
            raise ProvidedReportError("JSON을 읽을 수 없습니다.") from error
    data = deepcopy(_object(payload, "report_type provenance reported_totals reported_thresholds "
                           "summary_rows condition_rows within_rows cross_rows review_notes", "보고서"))
    if data["report_type"] != "provided_team_demo_v1":
        raise ProvidedReportError("지원하지 않는 report_type입니다.")
    provenance = _object(data["provenance"], "author source_url pr_url source_commit reported_run_id "
                         "reported_at model preprocessing runtime raw_files_received precision_note", "출처")
    for key, value in provenance.items():
        if key == "raw_files_received":
            if not isinstance(value, bool):
                raise ProvidedReportError("raw_files_received: true 또는 false가 필요합니다.")
        else:
            _text(value, f"출처 {key}")
    totals = _object(data["reported_totals"], "participants images pairs successful_pairs failed_pairs", "전체 요약")
    for key, value in totals.items():
        _count(value, key)
    if totals["successful_pairs"] + totals["failed_pairs"] != totals["pairs"]:
        raise ProvidedReportError("성공·실패 쌍 수의 합이 제공 전체 쌍 수와 다릅니다.")
    thresholds = _object(data["reported_thresholds"], "identity ssim lpips_similarity source_note", "제공 기준값")
    for key, value in thresholds.items():
        _text(value, key) if key == "source_note" else _number(value, key)

    schemas = {
        "summary_rows": ("label pairs reported_identity_above reported_warning reported_appearance_exceed reported_below_both", ("label",)),
        "condition_rows": ("condition pairs reported_candidates identity_min identity_max", ("condition",)),
        "within_rows": ("group condition identity ssim lpips_similarity reported_result", ("group", "condition")),
        "cross_rows": ("pair identity ssim lpips_similarity", ("pair",)),
    }
    metrics = {"identity", "ssim", "lpips_similarity", "identity_min", "identity_max"}
    text_keys = {"label", "condition", "group", "pair", "reported_result"}
    for name, (required, identity_keys) in schemas.items():
        rows = data[name]
        if not isinstance(rows, list) or len(rows) > MAX_ROWS:
            raise ProvidedReportError(f"{name}: 10,000행 이하의 목록이 필요합니다.")
        seen = set()
        for row in rows:
            _object(row, required, name, optional=("reported_result",) if name == "cross_rows" else ())
            for key, value in row.items():
                if key in text_keys:
                    _text(value, key)
                elif key in metrics:
                    _number(value, key, nullable=True)
                else:
                    _count(value, key)
            row_key = tuple(row[key].strip() for key in identity_keys)
            if row_key in seen:
                raise ProvidedReportError(f"{name}: 중복 행이 있습니다.")
            seen.add(row_key)
            if name == "summary_rows":
                categories = ("reported_warning", "reported_appearance_exceed", "reported_below_both")
                if sum(row[key] for key in categories) != row["pairs"]:
                    raise ProvidedReportError("제공한 세 분류의 합이 해당 요약 쌍 수와 다릅니다.")
                if row["reported_identity_above"] > row["pairs"]:
                    raise ProvidedReportError("제공 신원 기준 초과 수가 해당 요약 쌍 수를 넘습니다.")
            if name == "condition_rows":
                if row["reported_candidates"] > row["pairs"]:
                    raise ProvidedReportError("조건별 제공 후보 수가 해당 쌍 수를 넘습니다.")
                low, high = row["identity_min"], row["identity_max"]
                if low is not None and high is not None and low > high:
                    raise ProvidedReportError("제공 점수 범위의 최솟값이 최댓값보다 큽니다.")
    if sum(row["pairs"] for row in data["summary_rows"]) != totals["pairs"]:
        raise ProvidedReportError("제공 요약 행의 쌍 수 합이 전체 쌍 수와 다릅니다.")
    if sum(row["pairs"] for row in data["condition_rows"]) > totals["pairs"]:
        raise ProvidedReportError("제공 조건별 쌍 수 합이 전체 쌍 수를 넘습니다.")
    if len(data["within_rows"]) + len(data["cross_rows"]) > totals["pairs"]:
        raise ProvidedReportError("제공 상세 행 수가 전체 쌍 수를 넘습니다.")
    if not isinstance(data["review_notes"], list) or len(data["review_notes"]) > MAX_ROWS:
        raise ProvidedReportError("review_notes: 목록이 필요합니다.")
    for note in data["review_notes"]:
        _text(note, "검토 메모")
    return ProvidedReport(data)


def export_json(report: ProvidedReport) -> str:
    """제공 수치·판정·출처를 보존한 UTF-8용 JSON 문자열을 만든다."""
    return json.dumps(report.data, ensure_ascii=False, indent=2, allow_nan=False)


def summary_table(report: ProvidedReport) -> list[dict]:
    """담당자가 제공한 유형별 집계를 표시용 열 이름으로 옮긴다."""
    labels = ("제공 구분", "제공 요약 쌍 수", "제공 신원 기준 이상", "제공 경고", "제공 외형 기준 이상", "제공 두 기준 미만")
    keys = ("label", "pairs", "reported_identity_above", "reported_warning", "reported_appearance_exceed", "reported_below_both")
    return [dict(zip(labels, (row[key] for key in keys))) for row in report.data["summary_rows"]]


def condition_table(report: ProvidedReport) -> list[dict]:
    """담당자가 제공한 조건별 집계를 표시용 열 이름으로 옮긴다."""
    labels = ("제공 조건", "제공 요약 쌍 수", "제공 후보 수", "제공 신원 점수 최솟값", "제공 신원 점수 최댓값")
    keys = ("condition", "pairs", "reported_candidates", "identity_min", "identity_max")
    return [dict(zip(labels, (row[key] for key in keys))) for row in report.data["condition_rows"]]


def detail_table(report: ProvidedReport, kind="within") -> list[dict]:
    """선택한 그룹 유형의 제공 점수와 판정 원문을 표 행으로 옮긴다."""
    if kind not in ("within", "cross"):
        raise ValueError("kind는 within 또는 cross여야 합니다.")
    labels = ["사용자 그룹", "조건"] if kind == "within" else ["사용자 쌍 라벨"]
    keys = ["group", "condition"] if kind == "within" else ["pair"]
    labels += ["제공 신원 점수", "제공 SSIM", "제공 1−LPIPS", "제공 판정(원문)"]
    keys += ["identity", "ssim", "lpips_similarity", "reported_result"]
    return [dict(zip(labels, (row.get(key) for key in keys))) for row in report.data[f"{kind}_rows"]]


def build_html_report(report: ProvidedReport) -> str:
    """제공 자료와 범위·출처·해석 한계를 사진 없는 HTML 보고서로 만든다."""
    def text(value):
        """누락값 표기를 유지하며 HTML 표시 문자열을 이스케이프한다."""
        return escape("미제공" if value is None else str(value), quote=True)

    def table(rows):
        """제공 행을 이스케이프한 HTML 표로 만들고 빈 자료는 안내한다."""
        if not rows:
            return "<p>제공된 상세 행이 없습니다.</p>"
        header = "".join(f"<th>{text(key)}</th>" for key in rows[0])
        body = "".join("<tr>" + "".join(f"<td>{text(value)}</td>" for value in row.values()) + "</tr>" for row in rows)
        return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"

    data = report.data
    provenance, totals = data["provenance"], data["reported_totals"]
    warning = ("<p class='note'>원본 결과 파일을 수신하지 않았습니다. 담당자 제공 요약과 발췌 수치를 표시하며, "
               "전체 원시 결과·정밀도·재현성을 독립 검증하지 않았습니다.</p>" if not provenance["raw_files_received"] else
               "<p>원본 파일 수신 여부는 담당자 제공 메타데이터입니다. 이 도구가 점수나 판정을 재검증했다는 뜻은 아닙니다.</p>")
    coverage = (f"담당자 제공 참여자 {totals['participants']}명·이미지 {totals['images']}장. "
                f"담당자 제공 전체 요약 {totals['pairs']}쌍(성공 {totals['successful_pairs']}, 실패 {totals['failed_pairs']}). "
                f"이 문서에 제공된 상세 행: 같은 그룹 {len(data['within_rows'])}행, 다른 그룹 {len(data['cross_rows'])}행.")
    notes = "".join(f"<li>{text(note)}</li>" for note in data["review_notes"])
    source_rows = [{"출처 항목": key, "제공 내용": value} for key, value in provenance.items()]
    threshold_rows = [{"제공 기준 항목": key, "제공 내용": value} for key, value in data["reported_thresholds"].items()]
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>지오 제공 결과 정리</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;color:#172033}}
p,li{{line-height:1.7}}.note{{background:#fff3d6;padding:14px}}table{{border-collapse:collapse;width:100%;margin:16px 0}}
th,td{{border:1px solid #ccd3db;padding:9px;text-align:left;overflow-wrap:anywhere}}th{{background:#eef1f5}}</style>
</head><body><h1>지오 제공 결과 정리</h1><p>{text(SCOPE_NOTE)}</p>{warning}
<h2>제공 범위와 검증 한계</h2><p>{text(coverage)}</p><p>{text(COVERAGE_NOTE)}</p>
<p>아래 표의 점수·판정·후보 수는 계산 담당자가 제공한 값입니다. 이 문서는 임계값으로 다시 분류하지 않으며, 일반 인구의 성능이나 안전성을 보장하지 않습니다.</p>
<h2>담당자 제공 요약</h2>{table(summary_table(report))}<p class="note">{text(LABEL_CONFLICT_NOTE)}</p>
<h2>담당자 제공 조건별 요약</h2>{table(condition_table(report))}
<h2>같은 그룹의 제공 상세 행</h2>{table(detail_table(report, 'within'))}
<h2>다른 그룹의 제공 상세 행</h2>{table(detail_table(report, 'cross'))}
<h2>제공 기준값 — 표시용</h2>{table(threshold_rows)}<h2>출처와 계산 환경</h2>{table(source_rows)}
<h2>검토 메모</h2><ul>{notes}</ul></body></html>"""
