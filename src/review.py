"""실험 ③ 육안 검토: 검토 대상 선정, 검토 도구(HTML) 만들기, 결과 집계 (설계서 E절).

주의
- 검토 도구(review.html)에는 얼굴 이미지가 들어 있다 (육안 검토 목적, 사용자 승인).
  Drive의 sfic/results/03/review/ 에만 두고, Git에 커밋하거나 외부에 올리지 않는다. 공모전 종료 후 삭제.
- 어떤 쌍이 확인용·공인 쌍인지(정답표)는 HTML에 넣지 않고 review_key.csv에만 저장한다.
"""

import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import stats

LABELS = {"same": "같은 사람", "diff": "다른 사람", "unsure": "판단 불가"}


# ---------------------------------------------------------------
# 검토 대상 선정과 층별 가중 추정
# ---------------------------------------------------------------
def select_review_sample(cands, score_col="nearest_score", max_all=200, n_top=100, n_random=100, seed=stats.SEED):
    """최종 후보 중 육안 검토할 쌍을 고른다 (설계서 E절).

    - 후보가 max_all개 이하면 전부 (층 'all', 가중치 1)
    - 초과하면 유사도 상위 n_top개(층 'top', 가중치 1) + 나머지에서 무작위 n_random개(층 'random', 가중치 = 나머지 수 / n_random)
    돌려주는 값: (선정된 쌍 표[stratum, weight 열 추가], 층 정보 dict{층: {'N': 층 전체 수, 'n': 검토 수}})
    """
    cands = cands.sort_values(score_col, ascending=False)
    if len(cands) <= max_all:
        out = cands.assign(stratum="all", weight=1.0)
        return out, {"all": {"N": len(cands), "n": len(cands)}}
    top = cands.head(n_top)
    rest = cands.iloc[n_top:]
    rnd = rest.sample(n_random, random_state=seed)
    out = pd.concat([top.assign(stratum="top", weight=1.0),
                     rnd.assign(stratum="random", weight=len(rest) / n_random)])
    return out, {"top": {"N": len(top), "n": len(top)}, "random": {"N": len(rest), "n": n_random}}


def stratified_leak_estimate(reviewed, strata, n_candidates, n_total, n_boot=stats.N_BOOT, seed=stats.SEED):
    """층별 가중치로 추정한 유출 수와 비율, 층별 부트스트랩 95% 신뢰구간.

    - reviewed: 검토한 쌍 표 (stratum, leak[참/거짓] 열)
    - strata: select_review_sample이 돌려준 층 정보
    - n_candidates: 최종 후보 수 (보조 결과 분모), n_total: 검색한 합성 이미지 수 (주 결과 분모)
    """
    def estimate(df):
        # 층마다 (층 전체 수) × (검토한 쌍 중 유출 비율)을 더함
        return sum(strata[h]["N"] * df.loc[df["stratum"] == h, "leak"].mean()
                   for h in strata if (df["stratum"] == h).any())

    est = float(estimate(reviewed))
    rng = np.random.default_rng(seed)
    groups = {h: reviewed[reviewed["stratum"] == h] for h in strata}
    boots = np.empty(n_boot)
    for b in range(n_boot):
        # 층마다 따로 복원 추출 (층별 부트스트랩)
        sample = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups.values() if len(g)])
        boots[b] = estimate(sample)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "est_leak_count": est, "est_leak_count_ci95": [float(lo), float(hi)],
        "rate_of_total": est / n_total, "rate_of_total_ci95": [float(lo) / n_total, float(hi) / n_total],
        "rate_of_candidates": est / n_candidates if n_candidates else float("nan"),
        "rate_of_candidates_ci95": ([float(lo) / n_candidates, float(hi) / n_candidates] if n_candidates else [float("nan")] * 2),
        "n_total": int(n_total), "n_candidates": int(n_candidates),
        "n_reviewed": int(len(reviewed)), "n_leak_reviewed": int(reviewed["leak"].sum()),
    }


def majority_needed(n_reviewers):
    """주 결과 기준: 검토자의 3분의 2 이상(올림)이 "같은 사람"이어야 유출 인정. 2명→2, 3명→2, 4명→3"""
    return -(-2 * n_reviewers // 3)


def fleiss_kappa(table):
    """Fleiss' kappa (검토자 3명 이상의 일치도).

    table: (쌍 수, 범주 수) — 쌍마다 각 범주를 고른 검토자 수. 모든 쌍의 검토자 수가 같아야 한다.
    """
    t = np.asarray(table, dtype=float)
    n = t.sum(axis=1)
    if not np.allclose(n, n[0]) or n[0] < 2:
        raise ValueError("쌍마다 검토자 수가 같고 2명 이상이어야 함")
    n = n[0]
    p_j = t.sum(axis=0) / t.sum()                       # 범주별 전체 비율
    p_i = (np.sum(t ** 2, axis=1) - n) / (n * (n - 1))  # 쌍별 일치도
    p_bar, p_e = p_i.mean(), np.sum(p_j ** 2)
    return float((p_bar - p_e) / (1 - p_e)) if p_e < 1 else float("nan")


def item_id(*parts, seed=stats.SEED):
    """쌍마다 고정된 무작위 모양의 번호 (내용에서 만들어지므로 다시 만들어도 같고, 종류는 드러나지 않음)."""
    return hashlib.sha1(("|".join(map(str, parts)) + f"|{seed}").encode()).hexdigest()[:10]


# ---------------------------------------------------------------
# 검토 도구 (단일 HTML)
# ---------------------------------------------------------------
def image_data_uri(path, quality=95):
    """사진 파일 → HTML에 넣을 수 있는 data URI (JPEG 품질 95). 화면에 띄우지 않고 바이트만 만든다."""
    with Image.open(path) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def build_review_html(items, out_path, tool_id, title="합성 얼굴 신원 유출 육안 검토"):
    """검토 도구 HTML을 만든다.

    items: [{'id', 'section'('main'|'public'), 'left', 'right', 'left_label', 'right_label'}] — 이 순서대로 보여 줌
      left/right: 사진 파일 경로
    돌려주는 값: HTML 파일 크기(MB)
    """
    data = [{"id": it["id"], "section": it["section"], "l": image_data_uri(it["left"]), "r": image_data_uri(it["right"]),
             "ll": it["left_label"], "rl": it["right_label"]} for it in items]
    html = (_TEMPLATE.replace("__TITLE__", title)
            .replace("__TOOL_ID__", tool_id)
            .replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path.stat().st_size / 1e6


def load_responses(folder):
    """검토자들이 내려받은 CSV를 모두 읽어 하나의 표로. 같은 검토자·쌍이 여러 번 있으면 마지막 판정만 사용."""
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=["reviewer", "item_id", "section", "judgement", "seconds"]), []
    df = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
    df = df.sort_values("judged_at").drop_duplicates(["reviewer", "item_id"], keep="last")
    return df, [f.name for f in files]


_TEMPLATE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --bg:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781; --line:#e1e0d9;
          --same:#2a78d6; --diff:#eb6834; --unsure:#898781; --card:#ffffff; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font-family:system-ui,-apple-system,"Malgun Gothic","Apple SD Gothic Neo",sans-serif; }
  main { max-width:760px; margin:0 auto; padding:16px; }
  h1 { font-size:20px; margin:8px 0 4px; }
  p, li { color:var(--ink2); line-height:1.55; font-size:15px; }
  .bar { height:8px; background:var(--line); border-radius:4px; overflow:hidden; margin:8px 0 4px; }
  .bar > div { height:100%; background:var(--same); width:0; transition:width .2s; }
  .meta { display:flex; justify-content:space-between; font-size:13px; color:var(--muted); }
  .banner { background:#fff4ec; border:1px solid #f3c8b0; color:#7a3412; padding:8px 12px; border-radius:6px; font-size:14px; margin:8px 0; }
  .pair { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin:12px 0; }
  .pair figure { margin:0; background:var(--card); border:1px solid var(--line); border-radius:8px; padding:8px; text-align:center; }
  .pair img { width:100%; max-width:300px; aspect-ratio:1/1; object-fit:contain; display:block; margin:0 auto; }
  .pair figcaption { font-size:13px; color:var(--muted); margin-top:6px; }
  .buttons { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; }
  button { font:inherit; font-size:16px; padding:14px 8px; border-radius:8px; border:2px solid var(--line); background:var(--card); cursor:pointer; }
  button.same { border-color:var(--same); color:var(--same); }
  button.diff { border-color:var(--diff); color:var(--diff); }
  button.unsure { border-color:var(--unsure); color:var(--ink2); }
  button.chosen { color:#fff; }
  button.same.chosen { background:var(--same); } button.diff.chosen { background:var(--diff); } button.unsure.chosen { background:var(--unsure); }
  .row { display:flex; gap:8px; margin-top:12px; flex-wrap:wrap; }
  .row button { font-size:14px; padding:10px 12px; }
  input[type=text] { font:inherit; font-size:16px; padding:10px; border:1px solid var(--line); border-radius:6px; width:100%; max-width:320px; }
  .hidden { display:none; }
  kbd { border:1px solid var(--line); border-radius:3px; padding:0 4px; font-size:12px; }
</style>
</head>
<body>
<main>
  <section id="start">
    <h1>__TITLE__</h1>
    <p>왼쪽과 오른쪽 사진이 <b>같은 사람</b>인지 판정해 주세요. 점수는 보이지 않으며, 쌍의 순서는 섞여 있습니다.</p>
    <ul>
      <li>머리 모양·조명·표정·화질이 아니라 <b>얼굴 생김새(신원)</b>로 판단합니다.</li>
      <li>확신하기 어려우면 <b>판단 불가</b>를 고르세요.</li>
      <li>단축키: <kbd>1</kbd> 같은 사람 · <kbd>2</kbd> 다른 사람 · <kbd>3</kbd> 판단 불가 · <kbd>←</kbd> 이전</li>
      <li>진행 상황은 이 브라우저에 자동 저장되며, 언제든 <b>CSV 내려받기</b>로 결과를 저장할 수 있습니다. 끝나면 CSV를 담당자에게 전달해 주세요.</li>
      <li>이 파일에는 얼굴 사진이 들어 있습니다. 다른 곳에 올리거나 공유하지 마세요.</li>
    </ul>
    <p><label for="name">검토자 이름</label><br><input id="name" type="text" autocomplete="off"></p>
    <div class="row"><button id="begin" class="same">검토 시작 (이어하기)</button></div>
  </section>

  <section id="review" class="hidden">
    <div class="meta"><span id="who"></span><span id="count"></span></div>
    <div class="bar"><div id="prog"></div></div>
    <div id="banner" class="banner hidden">공인 확인 구간: 왼쪽은 LFW 사진입니다. 오른쪽 FFHQ 사진과 같은 사람인지 판정해 주세요.</div>
    <div class="pair">
      <figure><img id="L" alt=""><figcaption id="LL"></figcaption></figure>
      <figure><img id="R" alt=""><figcaption id="RL"></figcaption></figure>
    </div>
    <div class="buttons">
      <button class="same" data-j="same">같은 사람 (1)</button>
      <button class="diff" data-j="diff">다른 사람 (2)</button>
      <button class="unsure" data-j="unsure">판단 불가 (3)</button>
    </div>
    <div class="row">
      <button id="prev">← 이전으로</button>
      <button id="next">다음 미판정 쌍 →</button>
      <button id="dl">CSV 내려받기</button>
    </div>
  </section>

  <section id="done" class="hidden">
    <h1>검토를 모두 마쳤습니다</h1>
    <p>아래 버튼으로 결과 CSV를 내려받아 담당자에게 전달해 주세요. (이전 쌍으로 돌아가 수정할 수도 있습니다)</p>
    <div class="row"><button id="dl2" class="same">CSV 내려받기</button><button id="back">마지막 쌍으로 돌아가기</button></div>
  </section>
</main>
<script>
const TOOL_ID = "__TOOL_ID__";
const DATA = __DATA__;
const LABEL = {same:"같은 사람", diff:"다른 사람", unsure:"판단 불가"};
let state = {reviewer:"", pos:0, answers:{}};   // answers[id] = {judgement, seconds, judged_at}
let shownAt = null;

function key(){ return "review_" + TOOL_ID + "_" + state.reviewer; }
function save(){ try { localStorage.setItem(key(), JSON.stringify(state)); } catch(e) {} }
function load(name){
  try { const s = localStorage.getItem("review_" + TOOL_ID + "_" + name); if (s) return JSON.parse(s); } catch(e) {}
  return null;
}
function $(id){ return document.getElementById(id); }
function nDone(){ return Object.keys(state.answers).length; }

function show(pos){
  if (pos >= DATA.length) { finish(); return; }
  state.pos = Math.max(0, pos); save();
  const it = DATA[state.pos];
  $("start").classList.add("hidden"); $("done").classList.add("hidden"); $("review").classList.remove("hidden");
  $("L").src = it.l; $("R").src = it.r; $("LL").textContent = it.ll; $("RL").textContent = it.rl;
  $("banner").classList.toggle("hidden", it.section !== "public");
  $("who").textContent = "검토자: " + state.reviewer;
  $("count").textContent = (state.pos + 1) + " / " + DATA.length + " 번째 쌍 · 판정 완료 " + nDone();
  $("prog").style.width = (100 * nDone() / DATA.length) + "%";
  const a = state.answers[it.id];
  document.querySelectorAll(".buttons button").forEach(b => b.classList.toggle("chosen", !!a && a.judgement === b.dataset.j));
  shownAt = performance.now();
}
function judge(j){
  const it = DATA[state.pos];
  const prev = state.answers[it.id];
  const secs = (performance.now() - shownAt) / 1000;
  // 같은 쌍을 다시 판정하면 판정은 바꾸고, 걸린 시간은 더함
  state.answers[it.id] = {judgement:j, seconds:(prev ? prev.seconds : 0) + secs, judged_at:new Date().toISOString()};
  save();
  show(state.pos + 1);
}
function nextUnjudged(){
  for (let k = 0; k < DATA.length; k++) { const p = (state.pos + 1 + k) % DATA.length; if (!state.answers[DATA[p].id]) { show(p); return; } }
  finish();
}
function finish(){
  $("review").classList.add("hidden"); $("done").classList.remove("hidden");
  if (nDone() < DATA.length) { $("done").querySelector("h1").textContent = "아직 판정하지 않은 쌍이 " + (DATA.length - nDone()) + "개 있습니다"; }
  else { $("done").querySelector("h1").textContent = "검토를 모두 마쳤습니다"; }
}
function csv(){
  const rows = [["reviewer","item_id","section","order","judgement","judgement_ko","seconds","judged_at"]];
  DATA.forEach((it, k) => { const a = state.answers[it.id];
    if (a) rows.push([state.reviewer, it.id, it.section, k + 1, a.judgement, LABEL[a.judgement], a.seconds.toFixed(2), a.judged_at]); });
  const text = "﻿" + rows.map(r => r.map(v => '"' + String(v).replace(/"/g, '""') + '"').join(",")).join("\r\n");
  const blob = new Blob([text], {type:"text/csv;charset=utf-8"});
  const a = document.createElement("a");
  const stamp = new Date().toISOString().slice(0,16).replace(/[-:T]/g, "");
  a.href = URL.createObjectURL(blob); a.download = "review_" + state.reviewer.replace(/[^\w가-힣]/g, "_") + "_" + stamp + ".csv";
  document.body.appendChild(a); a.click(); a.remove();
}

$("begin").onclick = () => {
  const name = $("name").value.trim();
  if (!name) { alert("검토자 이름을 입력해 주세요."); return; }
  state = load(name) || {reviewer:name, pos:0, answers:{}};
  state.reviewer = name; show(state.pos);
};
document.querySelectorAll(".buttons button").forEach(b => b.onclick = () => judge(b.dataset.j));
$("prev").onclick = () => show(state.pos - 1);
$("next").onclick = nextUnjudged;
$("dl").onclick = csv; $("dl2").onclick = csv;
$("back").onclick = () => show(DATA.length - 1);
document.addEventListener("keydown", e => {
  if ($("review").classList.contains("hidden")) return;
  if (e.key === "1") judge("same"); else if (e.key === "2") judge("diff"); else if (e.key === "3") judge("unsure");
  else if (e.key === "ArrowLeft") show(state.pos - 1);
});
</script>
</body>
</html>
"""
