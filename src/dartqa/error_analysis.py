"""오답 자동 분류(오류 분석 초안)와 C vs C-1 짝 비교.

qa_score.score_runs 결과(scored)와 실행 기록(runs), 문항(questions), 공시 목록(disclosures.csv, 선택)을 받아
오답마다 근거 신호를 계산하고 오류 유형 하나(auto_type)를 붙인다. 사람이 확정한 라벨 파일(labels CSV:
system, qid, error_type, rationale, fix_idea)이 있으면 그 값이 우선한다(final_type).

신호 (열 이름)
- reached_groups / n_groups  정답 묶음 중 도구 결과(A는 검색 상위 k)에 한 번이라도 나온 묶음 수
- cited_groups               인용으로 맞힌 묶음 수,  dup_groups  같은 묶음을 2개 이상 인용(정정을 따로 셈)
- extra_other_corp / extra_other_event / extra_correction / extra_out_of_period / extra_unknown
                             정답 범위 밖 인용을 공시 목록으로 나눈 것
- tool_count / tool_count_ok C의 classify_event(기간 모드) 결과에서 질문 이벤트 원공시를 기간별로 센 값과 정답 일치 여부
                             (도구는 맞게 줬는데 모델이 틀렸는지 가르는 신호)
- gold_value_seen            금액·날짜 정답 문자열이 도구 결과에 나왔는지 (못 봤으면 청크 검색 실패 후보)
- answer_value_seen          조회 문항에서 모델이 답한 값이 도구 결과에 있는지 (없으면 근거 없는 값)
- top_corp_share             A: 검색 상위 5개 중 질문 회사 공시 비율 (낮으면 엉뚱한 기업 검색)
- refusal                    '확인할 수 없음' 류 답
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter

import pandas as pd

from .qa_parse import RCEPT_RE

ERROR_TYPES = {
    "tool_format": "도구 호출 형식 실패: JSON 형식·키 오류로 재요청 후에도 진행 불가",
    "wrong_corp": "엉뚱한 기업: 검색·인용이 질문과 다른 회사 공시",
    "retrieval_miss": "검색 실패: 정답 공시를 도구 결과·검색 상위에서 한 번도 보지 못함",
    "chunk_miss": "청크 검색 실패: 정답 공시는 찾았으나 값이 있는 부분(청크)을 보지 못함",
    "extraction_error": "값 추출 오류: 정답 값(또는 그 구성 값)이 보였는데 다른 숫자·날짜를 답함",
    "hallucination": "근거 없는 값: 답한 값이 도구 결과 어디에도 없음",
    "correction_dup": "정정 공시 혼동: 정정을 새 건으로 셈·정정 공시를 원공시로 봄·최종 정정 전 옛 값 사용",
    "wrong_event": "이벤트 혼동: 질문과 다른 이벤트 공시를 셈·인용",
    "period_error": "기간 오류: 질문 기간 밖 공시를 셈·인용",
    "count_error": "집계 오류: 필요한 공시는 받았으나 건수를 틀림",
    "incomplete_aggregation": "합산 누락: 합계 문항에서 일부 건만 조회·합산",
    "calc_error": "계산 오류: 건별 값은 맞으나 합산·단위 변환 실수",
    "compare_logic": "비교 판단 오류: 두 기간 건수는 맞게 쓰고 선택('같음' 등)을 틀림",
    "answer_format": "답 형식 오류: 값은 있으나 채점 형식을 벗어남",
    "evidence_missing": "근거 오류: 답은 맞으나 근거 접수번호 누락·범위 밖 인용",
    "gold_error": "평가셋 오류: 정답·근거 자체가 틀림",
    "other": "기타",
}

REFUSAL_RE = re.compile(r"확인할 수 없|알 수 없|찾을 수 없|없습니다\.?$")


# ---------------------------------------------------------------------- 보조
def _rcepts(text) -> list[str]:
    return RCEPT_RE.findall(str(text or ""))


def _tool_text(run: dict) -> str:
    return "\n".join(str(c.get("result") or "") for c in (run.get("tool_calls") or []))


def _seen_rcepts(run: dict, k_a: int = 5) -> set[str]:
    if run.get("retrieved"):
        ret = run["retrieved"]
        if ret and isinstance(ret[0], dict):
            ret = sorted(ret, key=lambda d: d.get("rank", 0))
            return {str(d.get("rcept_no")).zfill(14) for d in ret[:k_a]}
        return {str(x).zfill(14) for x in ret[:k_a]}
    return set(_rcepts(_tool_text(run)))


def _period_bounds(q: dict) -> list[tuple[str, str]]:
    return [(p["begin"], p["end"]) for p in q.get("periods") or []]


def _in_any(dt: str, bounds) -> bool:
    return any(b <= dt <= e for b, e in bounds)


def _amount_variants(v: int) -> list[str]:
    return [f"{v:,}", str(v)]


def _classify_tool_counts(run: dict, q: dict) -> list[int] | None:
    """C의 classify_event 기간 모드 결과를 모아 질문 이벤트 원공시를 질문 기간별로 센다."""
    ev, seen = q["event"], {}
    found = False
    for c in run.get("tool_calls") or []:
        if c.get("tool") != "classify_event":
            continue
        try:
            res = json.loads(c.get("result") or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        if res.get("input") != "period":
            continue
        found = True
        for line in res.get("events") or []:
            parts = line.split()
            if len(parts) >= 4 and parts[-2] == ev:
                seen[parts[0]] = parts[1].replace("-", "")
    if not found:
        return None
    return [sum(1 for d in seen.values() if b <= d <= e) for b, e in _period_bounds(q)]


def _gold_counts(q: dict) -> list[int]:
    a = q["answer"]
    if q["subtype"] == "compare":
        return [a["count_a"], a["count_b"]]
    if q["subtype"] == "count":
        return [a["value"]]
    return []


# ---------------------------------------------------------------------- 문항 하나
def case_signals(q: dict, run: dict, row: pd.Series, meta: pd.DataFrame | None) -> dict:
    groups = [set(g) for g in q["gold_evidence_groups"]]
    allowed = set().union(*groups) if groups else set()
    cited = str(row.get("cited") or "").split() if isinstance(row.get("cited"), str) else []
    seen = _seen_rcepts(run)
    bounds = _period_bounds(q)
    gidx = {r: i for i, g in enumerate(groups) for r in g}
    hits = Counter(gidx[c] for c in cited if c in gidx)
    extras = [c for c in cited if c not in allowed]
    ex = Counter()
    for c in extras:
        m = meta.loc[c] if meta is not None and c in meta.index else None
        if m is None:
            ex["unknown"] += 1
        elif m["corp_code"] != q["corp_code"]:
            ex["other_corp"] += 1
        elif str(m.get("is_correction")).lower() in ("true", "1"):
            ex["correction"] += 1
        elif m["label"] != q["event"]:
            ex["other_event"] += 1
        elif bounds and not _in_any(m["rcept_dt"], bounds):
            ex["out_of_period"] += 1
        else:
            ex["unknown"] += 1
    s = {
        "n_groups": len(groups),
        "reached_groups": sum(1 for g in groups if g & seen),
        "cited_groups": len(hits),
        "dup_groups": sum(1 for v in hits.values() if v > 1),
        **{f"extra_{k}": ex.get(k, 0) for k in ("other_corp", "other_event", "correction", "out_of_period", "unknown")},
        "refusal": bool(REFUSAL_RE.search(str(row.get("final_answer") or "").strip())),
        "tool_count": None, "tool_count_ok": None, "gold_value_seen": None, "answer_value_seen": None, "top_corp_share": None,
    }
    if q["subtype"] in ("count", "compare"):
        tc = _classify_tool_counts(run, q)
        if tc is not None:
            s["tool_count"] = "/".join(map(str, tc))
            s["tool_count_ok"] = tc == _gold_counts(q)
    if q["subtype"] in ("lookup_amount", "lookup_date") and run.get("tool_calls"):
        v = q["answer"]["value"]
        txt = _tool_text(run)
        cands = _amount_variants(v) if q["subtype"] == "lookup_amount" else [v, v.replace("-", ""), v.replace("-", ".")]
        s["gold_value_seen"] = any(c in txt for c in cands)
        try:
            pv = json.loads(row["parsed"])
        except (TypeError, json.JSONDecodeError):
            pv = None
        if isinstance(pv, int) and q["subtype"] == "lookup_amount":
            s["answer_value_seen"] = any(c in txt for c in _amount_variants(pv))
        elif isinstance(pv, str):
            s["answer_value_seen"] = any(c in txt for c in (pv, pv.replace("-", ""), pv.replace("-", ".")))
    if run.get("retrieved") and meta is not None:
        top = list(_seen_rcepts(run))
        own = [r for r in top if r in meta.index and meta.loc[r, "corp_code"] == q["corp_code"]]
        s["top_corp_share"] = round(len(own) / len(top), 2) if top else None
    return s


def auto_type(q: dict, row: pd.Series, s: dict) -> str:
    """신호로 정한 오류 유형 초안. 앞 규칙이 우선한다."""
    st = q["subtype"]
    if row.get("run_error"):
        return "other"
    if row.get("status") == "format_fail":
        return "tool_format"
    if row["answer_correct"]:
        return "evidence_missing"
    if st == "compare":
        try:
            p = json.loads(row["parsed"])
        except (TypeError, json.JSONDecodeError):
            p = {}
        if p.get("count_a") == q["answer"]["count_a"] and p.get("count_b") == q["answer"]["count_b"]:
            return "compare_logic"
    if row["parse_fail"] and not s["refusal"]:
        return "answer_format"
    n_extra = sum(s[f"extra_{k}"] for k in ("other_corp", "other_event", "correction", "out_of_period", "unknown"))
    if s["extra_other_corp"] and s["extra_other_corp"] * 2 >= max(n_extra, 1):
        return "wrong_corp"
    if s["top_corp_share"] is not None and s["top_corp_share"] < 0.5 and s["reached_groups"] == 0:
        return "wrong_corp"
    if s["n_groups"] and s["reached_groups"] == 0:
        return "retrieval_miss"
    if st in ("count", "compare"):
        if s["dup_groups"] or s["extra_correction"]:
            return "correction_dup"
        if s["extra_other_event"]:
            return "wrong_event"
        if s["extra_out_of_period"]:
            return "period_error"
        return "count_error"
    if st == "sum":
        if s["dup_groups"] or s["extra_correction"]:
            return "correction_dup"
        if s["extra_other_event"]:
            return "wrong_event"
        if s["cited_groups"] < s["n_groups"]:
            return "incomplete_aggregation"
        return "calc_error"
    if st == "lookup_date":
        if s["extra_correction"]:
            return "correction_dup"
        if s["extra_other_event"]:
            return "wrong_event"
        if s["extra_out_of_period"]:
            return "period_error"
        return "extraction_error"
    if st == "lookup_amount":
        if s["answer_value_seen"] is False and not s["refusal"]:
            return "hallucination"
        if s["gold_value_seen"] is False:
            return "chunk_miss"
        return "extraction_error"
    return "other"


# ---------------------------------------------------------------------- 전체
def load_meta(path) -> pd.DataFrame | None:
    if path is None:
        return None
    d = pd.read_csv(path, dtype=str)
    return d.drop_duplicates("rcept_no").set_index("rcept_no")[["corp_code", "corp_name", "label", "rcept_dt",
                                                                "is_correction", "report_nm"]]


def tag_errors(questions: list[dict], runs: list[dict], scored: pd.DataFrame,
               meta: pd.DataFrame | None = None, labels: pd.DataFrame | None = None) -> pd.DataFrame:
    qs = {q["qid"]: q for q in questions}
    rs = {(r.get("system"), r.get("qid")): r for r in runs}
    rows = []
    for _, row in scored[~scored["grounded_correct"]].iterrows():
        q = qs[row.qid]
        run = rs.get((row.system, row.qid), {})
        s = case_signals(q, run, row, meta)
        fmt = [f.get("category") for f in (run.get("format_log") or []) if f.get("category") not in ("ok", "ok_wrapped")]
        rows.append({
            "system": row.system, "qid": row.qid, "qtype": row.qtype, "subtype": row.subtype, "event": row.event,
            "corp_name": row.corp_name, "has_correction": row.has_correction, "question": row.question,
            "gold": row.gold, "answer": str(row.final_answer)[:200], "answer_correct": row.answer_correct,
            "status": row.status, "format_issues": "|".join(fmt), "tools_used": row.tools_used,
            "recall_at_5": row.recall_at_5, **s, "auto_type": auto_type(q, row, s),
        })
    out = pd.DataFrame(rows)
    out["error_type"], out["rationale"], out["fix_idea"] = "", "", ""
    if labels is not None and len(out):
        lab = labels.set_index(["system", "qid"])
        for i, r in out.iterrows():
            if (r.system, r.qid) in lab.index:
                l = lab.loc[(r.system, r.qid)]
                for c in ("error_type", "rationale", "fix_idea"):
                    v = l.get(c)
                    out.at[i, c] = "" if v is None or (isinstance(v, float) and math.isnan(v)) else v
    out["final_type"] = [e if e else a for e, a in zip(out["error_type"], out["auto_type"])]
    return out


def type_table(cases: pd.DataFrame, col: str = "final_type") -> pd.DataFrame:
    t = cases.pivot_table(index=col, columns="system", values="qid", aggfunc="count", fill_value=0)
    t["합계"] = t.sum(axis=1)
    t = t.sort_values("합계", ascending=False)
    t.insert(0, "설명", [ERROR_TYPES.get(i, "") for i in t.index])
    return t


def type_by_qtype(cases: pd.DataFrame, system: str, col: str = "final_type") -> pd.DataFrame:
    c = cases[cases.system == system]
    return c.pivot_table(index=col, columns="qtype", values="qid", aggfunc="count", fill_value=0)


def pair_table(scored: pd.DataFrame, a: str = "C", b: str = "C-1") -> pd.DataFrame:
    """두 시스템 문항별 정답 짝: 둘 다 정답/a만/b만/둘 다 오답 + 유형별."""
    x = scored[scored.system == a].set_index("qid")
    y = scored[scored.system == b].set_index("qid")
    j = pd.DataFrame({"qtype": x["qtype"], a: x["grounded_correct"], b: y["grounded_correct"]}).dropna()

    def cat(r):
        return "둘 다 정답" if r[a] and r[b] else f"{a}만 정답" if r[a] else f"{b}만 정답" if r[b] else "둘 다 오답"
    j["pair"] = j.apply(cat, axis=1)
    t = j.pivot_table(index="qtype", columns="pair", values=a, aggfunc="count", fill_value=0)
    t.loc["합계"] = t.sum()
    return t, j


def tool_count_check(questions: list[dict], runs: list[dict], scored: pd.DataFrame, system: str = "C") -> pd.DataFrame:
    """개수·비교 문항 전체에서 classify_event(기간 모드)가 준 건수가 정답과 같은지, 그리고 최종 답이 맞았는지.
    '도구 맞음 + 답 틀림'이 많으면 병목은 분류기가 아니라 모델이 도구 결과를 읽고 세는 단계다."""
    qs = {q["qid"]: q for q in questions}
    rs = {r.get("qid"): r for r in runs if r.get("system") == system}
    sc = scored[scored.system == system].set_index("qid")
    rows = []
    for qid, r in rs.items():
        q = qs.get(qid)
        if q is None or q["subtype"] not in ("count", "compare") or qid not in sc.index:
            continue
        tc = _classify_tool_counts(r, q)
        rows.append({"qid": qid, "qtype": q["qtype"], "gold_counts": "/".join(map(str, _gold_counts(q))),
                     "tool_counts": None if tc is None else "/".join(map(str, tc)),
                     "tool_ok": None if tc is None else tc == _gold_counts(q),
                     "answer_ok": bool(sc.loc[qid, "grounded_correct"])})
    return pd.DataFrame(rows)


def tool_count_summary(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return t
    lab = t.apply(lambda r: "도구 호출 없음/형식 실패" if r.tool_ok is None or r.tool_ok != r.tool_ok else
                  ("도구 맞음" if r.tool_ok else "도구 틀림"), axis=1)
    x = pd.crosstab(lab, t.answer_ok.map({True: "답 맞음", False: "답 틀림"}), margins=True, margins_name="합계")
    x.index.name, x.columns.name = "도구 결과", None
    return x
