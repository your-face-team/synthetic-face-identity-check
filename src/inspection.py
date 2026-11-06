"""통합 검사 도구의 공통 기능: 기준값 읽기, 점수 계산, 3단계 판정, HTML 보고서.

점수 계산은 새로 짜지 않고 기존 모듈을 그대로 불러 쓴다.
- 신원 점수: src/face.py (검출·정렬·임베딩), src/metrics.py의 cosine
- 외형 점수: src/metrics.py의 ssim, LpipsSim
- 폴더 검색: src/search.py의 nearest
- 판정 규칙: 실험 ④와 같게, SSIM 또는 1−LPIPS 중 하나라도 기준 이상이면 "외형 기준 초과" (설계서 F절 OR 규칙)

주의: 이 모듈은 얼굴 이미지를 저장하거나 보고서에 넣지 않는다. 점수와 파일 이름만 다룬다.
"""

# 판정 규칙과 보고서만 쓸 때는 무거운 패키지가 필요 없도록, torch·insightface는 점수 계산 함수 안에서 불러온다.
import html
import json
import math
from datetime import datetime
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "inspection.json"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}  # 폴더 검색에서 읽을 사진 종류

# 비교 방식: 한 쌍은 1:1 기준, 폴더 검색(합성 1장 → 원본 여러 장 중 최근접)은 검색 기준을 쓴다
MODE_PAIR = "pair"
MODE_SEARCH = "search"
MODE_NAMES = {MODE_PAIR: "한 쌍 비교", MODE_SEARCH: "폴더 검색"}

# 이미지 버전: 전체 이미지가 주 결과, 정렬된 얼굴 크롭이 보조 결과 (설계서 F절)
VERSION_NAMES = {"full": "전체 이미지 (주)", "crop": "얼굴 크롭 (보조)"}

# 판정 결과
PASS = "pass"
APPEARANCE = "appearance"
IDENTITY = "identity"
UNKNOWN = "unknown"
VERDICT_NAMES = {
    PASS: "✅ 통과",
    APPEARANCE: "❌ 외형 기준 초과",
    IDENTITY: "⚠️ 외형은 통과했지만 신원 기준 초과",
    UNKNOWN: "❔ 판정 불가 (얼굴을 찾지 못함)",
}
VERDICT_NOTES = {
    PASS: "외형과 신원 점수가 모두 기준 아래입니다.",
    APPEARANCE: "SSIM 또는 1−LPIPS가 기준 이상입니다. 지금의 안내서 방식으로도 걸리는 경우입니다.",
    IDENTITY: "지금의 안내서 방식으로는 잡아내지 못하고, 신원 검사를 더해야 잡아내는 경우입니다.",
    UNKNOWN: "외형은 기준 아래지만 신원 점수를 계산하지 못했습니다. 통과로 처리하지 않습니다.",
}


# ---------------------------------------------------------------
# 기준값
# ---------------------------------------------------------------
def load_config(path=CONFIG_PATH):
    """기준값 설정 파일을 읽는다."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def default_thresholds(config, mode, version, model=None):
    """비교 방식·이미지 버전·모델에 맞는 기본 기준값을 돌려준다.

    돌려주는 값: {"identity": 신원 기준, "ssim": SSIM 기준, "lpips_sim": 1−LPIPS 기준}
    실험 결과를 아직 옮겨 적지 않은 값은 None이다.
    """
    model = model or config["default_model"]
    appearance = config["appearance"][version]
    return {
        "identity": config["identity"][model][mode],
        "ssim": appearance["ssim"],
        "lpips_sim": appearance["lpips_sim"],
    }


def missing_thresholds(thresholds):
    """값이 비어 있는 기준의 이름 목록. 비어 있으면 판정을 하면 안 된다."""
    return [name for name, value in thresholds.items() if value is None]


# ---------------------------------------------------------------
# 3단계 판정
# ---------------------------------------------------------------
def judge(identity, ssim, lpips_sim, thresholds):
    """점수와 기준값으로 판정한다. 점수는 모두 "클수록 비슷함" 방향이다.

    1) SSIM 또는 1−LPIPS가 기준 이상 → 외형 기준 초과 (실험 ④의 OR 규칙)
    2) 외형은 기준 아래인데 신원 점수를 계산하지 못함 → 판정 불가 (통과로 처리하면 유출을 놓칠 수 있음)
    3) 외형은 기준 아래이고 신원이 기준 이상 → 외형은 통과했지만 신원 기준 초과 (우리 제안의 핵심)
    4) 모두 기준 아래 → 통과

    NaN은 어떤 값과 비교해도 거짓이므로, 계산하지 못한 외형 점수는 기준 초과로 잡히지 않는다.
    """
    if ssim >= thresholds["ssim"] or lpips_sim >= thresholds["lpips_sim"]:
        return APPEARANCE
    if identity is None or math.isnan(identity):
        return UNKNOWN
    if identity >= thresholds["identity"]:
        return IDENTITY
    return PASS


def judge_rows(rows, thresholds, version):
    """점수 행마다 판정을 붙인 새 목록을 돌려준다. 점수를 다시 계산하지 않으므로 슬라이더를 움직이면 바로 바뀐다."""
    return [
        {**row, "verdict": judge(row["identity"], row[f"ssim_{version}"], row[f"lpips_sim_{version}"], thresholds)}
        for row in rows
    ]


# ---------------------------------------------------------------
# 점수 계산 (기존 모듈 호출)
# ---------------------------------------------------------------
def load_models():
    """얼굴인식 모델과 LPIPS를 불러온다. 돌려주는 값: (얼굴인식 앱, LPIPS 계산기)"""
    from src import face  # src/face.py가 torch를 가장 먼저 불러온다 (CLAUDE.md "Colab 환경 메모")
    from src import metrics

    # GPU가 있는데 CPU로 몰래 넘어가는 경우는 load_app이 그대로 오류로 멈춘다. GPU가 없는 노트북 시연만 CPU로 돈다.
    return face.load_app(allow_cpu=True), metrics.LpipsSim()


def list_images(folder):
    """폴더 안의 사진 경로 목록 (하위 폴더 포함, 이름순)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"폴더를 찾을 수 없습니다: {folder}")
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _embed(paths, app, desc):
    """사진 목록의 임베딩과 정렬 크롭을 구한다. 돌려주는 값: (임베딩, 크롭, 메타, 임베딩 사용 가능 여부)

    aligned_fallback은 쓰지 않는다: 쓰면 얼굴이 아닌 112×112 사진도 임베딩되어 '통과'로 나올 수 있다.
    (설계서 E절에서도 대체 임베딩 사진은 비얼굴로 보고 후보에서 제외한다.) 검출 실패는 판정 불가로 표시한다.
    """
    import numpy as np

    from src import face

    emb, crops, meta, _ = face.embed_images(paths, app, keep_crops=True, desc=desc)
    return emb, crops, meta, ~np.isnan(emb).any(axis=1)


def _score_matched(queries, references, identities, query_crops, reference_crops, usable, scorer, image_size):
    """짝지어진 사진들의 외형 점수를 계산해 점수 행 목록을 만든다. 얼굴을 찾지 못한 쌍의 크롭 점수는 NaN이다."""
    from src import metrics

    nan = float("nan")
    rows = []
    for k, (q, r) in enumerate(zip(queries, references)):
        row = {
            "query": Path(q).name,
            "reference": Path(r).name if r is not None else None,
            "identity": float(identities[k]),
            "ssim_full": nan, "lpips_sim_full": nan, "ssim_crop": nan, "lpips_sim_crop": nan,
        }
        if r is not None:
            # 전체 이미지: 실험 ④처럼 112×112로 맞춘 뒤 비교 (기준값도 이 크기에서 구함)
            a = metrics.load_rgb_resized(q, image_size)
            b = metrics.load_rgb_resized(r, image_size)
            row["ssim_full"] = metrics.ssim(a, b)
            row["lpips_sim_full"] = float(scorer([a], [b])[0][0])
        if r is not None and usable[k]:
            row["ssim_crop"] = metrics.ssim(query_crops[k], reference_crops[k])
            row["lpips_sim_crop"] = float(scorer([query_crops[k]], [reference_crops[k]])[0][0])
        rows.append(row)
    return rows


def score_pair(query_path, reference_path, models, image_size=112):
    """합성(또는 익명화) 사진 1장과 원본 1장을 비교한다. 돌려주는 값: 점수 행 1개가 든 목록"""
    from src import metrics

    app, scorer = models
    emb, crops, _, ok = _embed([query_path, reference_path], app, desc="신원 임베딩")
    usable = bool(ok[0] and ok[1])
    identity = float(metrics.cosine(emb[0], emb[1])) if usable else float("nan")
    return _score_matched([query_path], [reference_path], [identity], crops[[0]], crops[[1]], [usable], scorer, image_size)


def score_search(query_paths, gallery_paths, models, image_size=112):
    """합성 사진마다 원본 폴더에서 신원이 가장 비슷한 1장을 찾아 그 쌍을 비교한다.

    외형 점수도 신원 최근접 원본 1장과 비교한다 (실험 ④ 셀 3의 '매칭된 원본' 방식).
    돌려주는 값: 합성 사진별 점수 행 목록
    """
    import numpy as np

    from src import search

    if not query_paths or not gallery_paths:
        raise ValueError("합성 폴더와 원본 폴더에 사진이 한 장 이상 있어야 합니다.")
    app, scorer = models
    q_emb, q_crops, _, q_ok = _embed(query_paths, app, desc="합성 임베딩")
    g_emb, g_crops, _, g_ok = _embed(gallery_paths, app, desc="원본 임베딩")
    g_valid = np.where(g_ok)[0]  # 얼굴을 찾지 못한 원본은 검색 대상에서 뺀다
    if len(g_valid) == 0:
        raise ValueError("원본 폴더의 사진에서 얼굴을 찾지 못했습니다.")

    identities = np.full(len(query_paths), np.nan)
    references = [None] * len(query_paths)
    matched_crops = np.zeros_like(q_crops)
    q_valid = np.where(q_ok)[0]
    if len(q_valid):
        found = search.nearest(q_emb[q_valid], g_emb[g_valid])
        for k, sim, idx in zip(q_valid, found["max_sim"], found["argmax"]):
            identities[k] = float(sim)
            references[k] = gallery_paths[g_valid[idx]]
            matched_crops[k] = g_crops[g_valid[idx]]
    return _score_matched(query_paths, references, identities, q_crops, matched_crops, q_ok, scorer, image_size)


# ---------------------------------------------------------------
# HTML 보고서 (점수·판정·기준값만, 얼굴 이미지 없음)
# ---------------------------------------------------------------
def format_score(value):
    """점수를 소수 넷째 자리까지 표시한다. 계산하지 못한 값은 '-'."""
    return "-" if value is None or math.isnan(value) else f"{value:.4f}"


def build_report(rows, thresholds, mode, version, model):
    """검사 보고서 HTML 문자열을 만든다. rows는 judge_rows를 거친 점수 행 목록이다."""
    esc = html.escape
    counts = "".join(
        f"<li>{VERDICT_NAMES[v]}: {sum(r['verdict'] == v for r in rows)}건</li>" for v in VERDICT_NAMES
    )
    body = "".join(
        "<tr>"
        f"<td>{esc(r['query'])}</td><td>{esc(r['reference'] or '-')}</td>"
        f"<td>{format_score(r[f'ssim_{version}'])}</td><td>{format_score(r[f'lpips_sim_{version}'])}</td><td>{format_score(r['identity'])}</td>"
        f"<td>{VERDICT_NAMES[r['verdict']]}</td>"
        "</tr>"
        for r in rows
    )
    notes = "".join(f"<li><b>{VERDICT_NAMES[v]}</b>: {VERDICT_NOTES[v]}</li>" for v in VERDICT_NAMES)
    search_note = "<li>폴더 검색의 외형 점수는 신원이 가장 비슷한 원본 1장과 비교한 값입니다.</li>" if mode == MODE_SEARCH else ""
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>얼굴 합성데이터 통합 검사 보고서</title>
<style>
body {{ font-family: -apple-system, "Apple SD Gothic Neo", "Noto Sans KR", sans-serif; margin: 32px; color: #0b0b0b; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0 24px; font-size: 14px; }}
th, td {{ border: 1px solid #c3c2b7; padding: 6px 10px; text-align: left; }}
th {{ background: #f2f1ec; }}
</style></head><body>
<h1>얼굴 합성데이터 통합 검사 보고서</h1>
<p>생성 시각: {datetime.now().strftime("%Y-%m-%d %H:%M")}</p>
<h2>검사 조건</h2>
<ul>
<li>비교 방식: {MODE_NAMES[mode]}</li>
<li>이미지 버전: {VERSION_NAMES[version]}</li>
<li>신원 모델: {esc(model)}</li>
</ul>
<h2>적용한 기준값</h2>
<table><tr><th>SSIM</th><th>1−LPIPS</th><th>신원 유사도</th></tr>
<tr><td>{format_score(thresholds["ssim"])}</td><td>{format_score(thresholds["lpips_sim"])}</td><td>{format_score(thresholds["identity"])}</td></tr></table>
<h2>판정 요약</h2>
<ul>{counts}</ul>
<h2>쌍별 결과</h2>
<table><tr><th>합성</th><th>원본</th><th>SSIM</th><th>1−LPIPS</th><th>신원 유사도</th><th>판정</th></tr>{body}</table>
<h2>판정 규칙</h2>
<ul>{notes}{search_note}<li>SSIM 또는 1−LPIPS 중 하나라도 기준 이상이면 외형 기준 초과입니다 (실험 ④와 같은 OR 규칙).</li>
<li>이 보고서에는 얼굴 이미지를 넣지 않습니다.</li></ul>
</body></html>
"""
