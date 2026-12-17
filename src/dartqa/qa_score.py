"""QA 자동 채점, 분해 평가, 오류 분석 양식.

## 시스템 실행 기록 형식
run_qa.py(dartqa.run_qa)가 쓰는 <out_dir>/<시스템>.jsonl 을 그대로 읽는다 (같은 qid가 여러 줄이면 마지막 줄).
쓰는 키: qid, system, answer, evidence, status, format_failures, sec, n_tool_calls,
 retrieved (A·B: [{"rank", "rcept_no", ...}]) / tool_calls (C·C-1: [{"tool", "arguments", "result"(문자열)}])
- C·C-1의 검색 결과는 tool_calls 중 search_disclosure 의 result 문자열에서 접수번호를 나온 순서대로 뽑는다.
- 다른 형식(final_answer, latency_s, retrieved=[[접수번호...]])도 normalize_record가 받아 준다.

## 지표 (문항 단위 → 시스템 평균)
- answer_correct  숫자만 정답 일치: count 정확히 일치 / 금액 상대오차 ≤ AMOUNT_TOL / 날짜 일치 /
                  compare는 선택과 두 건수 모두 일치 (선택만 맞은 경우는 choice_correct로 따로)
- grounded_correct 근거 뒷받침 정답: answer_correct 이면서
                  (1) 정답 이벤트 건마다 묶음 중 하나 이상 인용 (2) 인용한 접수번호가 모두 인정 묶음 안
                  정답이 0건이면 (1)은 자동 충족, (2)에 따라 아무것도 인용하지 않아야 한다.
- evidence_recall / evidence_precision  위 (1)(2)의 비율 버전
- recall_at_5     검색 결과 상위 5개 청크(호출이 여러 번이면 각 호출 상위 5개의 합집합)에 정답 묶음이
                  들어간 비율, 분모 = min(정답 건수, 5). 정답 0건이거나 검색을 안 한 문항은 제외(NaN)하고 표본 수를 같이 보고
- n_tool_calls, latency_s, parse_fail(답 형식 파싱 실패), format_fail(도구 호출 JSON 형식 실패가 1회 이상)
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from .qa_parse import RCEPT_RE, extract_rcept_nos, parse_amount_krw, parse_compare, parse_count, parse_date

AMOUNT_TOL = 0.005   # 금액 상대오차 허용 0.5% (억 단위 반올림 답 허용, 리포트에 명시)
RECALL_K = 5
SMALL_N = 10         # 분해 평가에서 표본이 이보다 적으면 '표본 적음' 표시
FORMAT_OK = {"ok", "ok_wrapped"}   # 노트북 00의 관대 기준


# ====================================================================== 문항 하나 채점
def _answer_check(q: dict, text: str) -> dict:
    st, gold = q["subtype"], q["answer"]
    r = {"parsed": None, "answer_correct": False, "choice_correct": None, "parse_fail": False}
    if st == "count":
        v = parse_count(text)
        r["parsed"] = v
        r["answer_correct"] = v is not None and v == gold["value"]
    elif st in ("sum", "lookup_amount"):
        v = parse_amount_krw(text)
        r["parsed"] = v
        g = gold["value"]
        r["answer_correct"] = v is not None and (abs(v - g) <= AMOUNT_TOL * abs(g) if g else v == 0)
    elif st == "lookup_date":
        v = parse_date(text)
        r["parsed"] = v
        r["answer_correct"] = v == gold["value"]
    elif st == "compare":
        pa, pb = q["periods"]
        v = parse_compare(text, pa["aliases"], pb["aliases"])
        r["parsed"] = v
        r["choice_correct"] = v["choice"] == gold["choice"]
        r["answer_correct"] = (r["choice_correct"] and v["count_a"] == gold["count_a"]
                               and v["count_b"] == gold["count_b"])
        r["parse_fail"] = v["choice"] is None
        return r
    r["parse_fail"] = r["parsed"] is None
    return r


def _evidence_check(q: dict, cited: list[str]) -> dict:
    groups = [set(g) for g in q["gold_evidence_groups"]]
    allowed = set().union(*groups) if groups else set()
    hit = sum(1 for g in groups if g & set(cited))
    extra = [c for c in cited if c not in allowed]
    return {
        "evidence_recall": hit / len(groups) if groups else (1.0 if not cited else 0.0),
        "evidence_precision": (len(cited) - len(extra)) / len(cited) if cited else (1.0 if not groups else 0.0),
        "evidence_ok": hit == len(groups) and not extra,
        "n_cited": len(cited), "n_extra": len(extra),
    }


def recall_at_k(q: dict, retrieved: list[list[str]] | None, k: int = RECALL_K) -> float:
    groups = [set(g) for g in q["gold_evidence_groups"]]
    if not groups or not retrieved:
        return math.nan
    top = set()
    for call in retrieved:
        top |= {str(x).zfill(14) for x in call[:k]}
    hit = sum(1 for g in groups if g & top)
    return hit / min(len(groups), k)


def _ranked_rcepts(x) -> list[str]:
    if isinstance(x, dict):
        return [str(x.get("rcept_no", "")).zfill(14)]
    if isinstance(x, (list, tuple)):
        if x and isinstance(x[0], dict):
            return [str(d.get("rcept_no", "")).zfill(14) for d in sorted(x, key=lambda d: d.get("rank", 0))]
        return [str(v).zfill(14) for v in x]
    return RCEPT_RE.findall(str(x or ""))


def normalize_record(run: dict) -> dict:
    """run_qa.py 기록(answer, sec, retrieved=dict 목록, tool_calls.result=문자열)과 다른 형식을 한 형식으로."""
    calls = run.get("tool_calls") or []
    retrieved = run.get("retrieved")
    if retrieved and isinstance(retrieved, list) and retrieved and isinstance(retrieved[0], dict):
        retrieved = [_ranked_rcepts(retrieved)]
    elif retrieved and isinstance(retrieved, list) and not isinstance(retrieved[0], (list, tuple)):
        retrieved = [_ranked_rcepts(retrieved)]
    if not retrieved:
        retrieved = [_ranked_rcepts(c.get("result")) for c in calls if c.get("tool") == "search_disclosure"
                     and not c.get("error")]
    if "format_failures" in run:
        fmt_fail = bool(run.get("format_failures"))
    else:
        fmt_fail = any(c.get("format_status") not in FORMAT_OK for c in calls if c.get("format_status"))
    status = run.get("status")
    return {
        "qid": run.get("qid"), "system": run.get("system"),
        "final_answer": run.get("final_answer", run.get("answer")) or "",
        "evidence": run.get("evidence"), "raw_output": run.get("raw_output") or "",
        "retrieved": retrieved or None, "tool_calls": calls,
        "n_tool_calls": run.get("n_tool_calls", len(calls)),
        "format_fail": fmt_fail or status == "format_fail",
        "latency_s": run.get("latency_s", run.get("sec")),
        "status": status,
        "error": run.get("error") or ("error" if status == "error" else None),
    }


def score_one(q: dict, run: dict) -> dict:
    run = normalize_record(run)
    text = run["final_answer"]
    if not text and run.get("evidence") is None:
        text = run["raw_output"]
    cited = extract_rcept_nos(run.get("evidence"), run["raw_output"])
    a = _answer_check(q, text)
    e = _evidence_check(q, cited)
    calls = run["tool_calls"]
    return {
        "qid": q["qid"], "system": run.get("system"), "split": q.get("split"),
        "qtype": q["qtype"], "subtype": q["subtype"], "event": q["event"], "market": q["market"],
        "corp_name": q["corp_name"], "doc_len_chars": q.get("doc_len_chars"),
        "has_correction": q["flags"].get("has_correction"), "zero_answer": q["flags"].get("zero_answer"),
        "question": q["question"], "gold": q["answer"]["text"], "gold_evidence": " ".join(q["gold_evidence"]),
        "final_answer": text, "cited": " ".join(cited), "parsed": json.dumps(a["parsed"], ensure_ascii=False),
        "answer_correct": bool(a["answer_correct"]), "choice_correct": a["choice_correct"],
        "grounded_correct": bool(a["answer_correct"] and e["evidence_ok"]),
        "evidence_recall": e["evidence_recall"], "evidence_precision": e["evidence_precision"],
        "n_cited": e["n_cited"], "n_extra": e["n_extra"],
        "recall_at_5": recall_at_k(q, run.get("retrieved")),
        "n_tool_calls": run["n_tool_calls"],
        "tools_used": "|".join(c.get("tool", "?") for c in calls),
        "format_fail": run["format_fail"],
        "status": run["status"],
        "parse_fail": a["parse_fail"],
        "latency_s": run.get("latency_s"),
        "run_error": run.get("error"),
    }


def score_runs(questions: list[dict], runs: list[dict], split: str | None = "eval") -> pd.DataFrame:
    """questions(qa jsonl)와 runs(여러 시스템 섞여도 됨)를 맞춰 채점. 실행 기록이 없는 문항은 오답(no_run)으로 넣는다."""
    qs = {q["qid"]: q for q in questions if split is None or q.get("split") == split}
    by_sys: dict[str, dict] = {}
    for r in runs:
        by_sys.setdefault(r["system"], {})[r["qid"]] = r
    rows = []
    for sysname, rs in by_sys.items():
        for qid, q in qs.items():
            run = rs.get(qid) or {"system": sysname, "final_answer": "", "evidence": [], "error": "no_run"}
            run.setdefault("system", sysname)
            rows.append(score_one(q, run))
    return pd.DataFrame(rows)


# ====================================================================== 요약과 분해
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def _agg(g: pd.DataFrame) -> dict:
    n = len(g)
    gc, ac = int(g["grounded_correct"].sum()), int(g["answer_correct"].sum())
    lo, hi = wilson(gc, n)
    rec = g["recall_at_5"].dropna()
    return {
        "n": n,
        "grounded_acc": gc / n if n else math.nan,
        "grounded_ci95": f"[{lo:.2f}, {hi:.2f}]" if n else "",
        "answer_acc": ac / n if n else math.nan,
        "evidence_recall": g["evidence_recall"].mean(),
        "evidence_precision": g["evidence_precision"].mean(),
        "recall_at_5": rec.mean() if len(rec) else math.nan,
        "n_recall": len(rec),
        "tool_calls_mean": g["n_tool_calls"].mean(),
        "latency_mean_s": pd.to_numeric(g["latency_s"], errors="coerce").mean(),
        "latency_p50_s": pd.to_numeric(g["latency_s"], errors="coerce").median(),
        "format_fail_rate": g["format_fail"].mean(),
        "parse_fail_rate": g["parse_fail"].mean(),
        "small_n": n < SMALL_N,
    }


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{"system": s, **_agg(g)} for s, g in scored.groupby("system", sort=True)])


def add_length_bucket(scored: pd.DataFrame, cuts: tuple[float, float] | None = None) -> tuple[pd.DataFrame, tuple]:
    """근거 공시 평균 길이(문자 수) 3분위 구간. cuts를 주지 않으면 문항 기준 3분위를 계산해 돌려준다
    (같은 cuts를 모든 시스템에 써야 비교가 맞다. 문항 단위로 계산하므로 시스템 수와 무관)."""
    s = scored.copy()
    lens = s.drop_duplicates("qid")["doc_len_chars"].dropna()
    if cuts is None:
        cuts = (float(lens.quantile(1 / 3)), float(lens.quantile(2 / 3))) if len(lens) >= 3 else (math.inf, math.inf)

    def b(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "근거없음(0건)"
        return "짧음" if v <= cuts[0] else "중간" if v <= cuts[1] else "김"
    s["doc_len_bucket"] = s["doc_len_chars"].map(b)
    return s, cuts


BREAKDOWNS = {"질문 유형": "qtype", "이벤트 유형": "event", "공시 길이": "doc_len_bucket", "시장": "market",
              "정정 포함": "has_correction"}


def breakdown(scored: pd.DataFrame, by: str, metrics=("grounded_acc", "answer_acc", "recall_at_5")) -> pd.DataFrame:
    """행 = by 값, 열 = (지표, 시스템). n 열과 '표본 적음' 표시 포함."""
    rows = []
    for (val, sysname), g in scored.groupby([by, "system"], sort=True, dropna=False):
        a = _agg(g)
        rows.append({by: val, "system": sysname, "n": a["n"], **{m: a[m] for m in metrics}})
    t = pd.DataFrame(rows)
    wide = t.pivot_table(index=by, columns="system", values=list(metrics), aggfunc="first")
    n = t.groupby(by)["n"].first().rename("n")
    out = wide.round(3)
    out.columns = [f"{m}|{s}" for m, s in out.columns]
    out.insert(0, "n", n)
    out.insert(1, "note", ["표본 적음" if v < SMALL_N else "" for v in n])
    return out


def all_breakdowns(scored: pd.DataFrame, cuts=None) -> dict[str, pd.DataFrame]:
    s, cuts = add_length_bucket(scored, cuts)
    return {name: breakdown(s, col) for name, col in BREAKDOWNS.items()}


def mcnemar(scored: pd.DataFrame, sys_a: str, sys_b: str, metric: str = "grounded_correct") -> dict:
    """같은 문항에서 두 시스템의 정답 여부 짝 비교 (정확 이항 검정, 양측)."""
    a = scored[scored.system == sys_a].set_index("qid")[metric]
    b = scored[scored.system == sys_b].set_index("qid")[metric]
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    b01 = int(((~j.a.astype(bool)) & j.b.astype(bool)).sum())
    b10 = int((j.a.astype(bool) & ~j.b.astype(bool)).sum())
    n = b01 + b10
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b01, b10) + 1)) / 2 ** n)
    return {"a": sys_a, "b": sys_b, "metric": metric, "n_pairs": len(j), "a_only": b10, "b_only": b01, "p_value": p}


# ====================================================================== 오류 분석 양식
ERROR_TYPES = {
    "retrieval_miss": "검색 실패: 정답 공시가 검색 결과(상위 5)에 없음",
    "wrong_event": "이벤트 오분류: 다른 이벤트 공시를 세거나 빠뜨림 (classify_event 오류 포함)",
    "correction_dup": "정정 공시 처리 오류: 정정 공시를 별도 건으로 셈/옛 금액 사용",
    "period_error": "기간 해석 오류: 기간 경계·연도를 잘못 적용",
    "count_error": "집계 오류: 목록은 맞게 얻었으나 개수를 틀림",
    "calc_error": "계산 오류: 금액 합산·단위 변환 실수",
    "tool_format": "도구 호출 형식 오류: JSON·인자 형식 실패로 진행 불가",
    "tool_choice": "도구 선택 오류: 필요한 도구를 쓰지 않거나 엉뚱한 도구 사용",
    "hallucination": "근거 없는 생성: 검색 결과에 없는 값·접수번호를 만듦",
    "evidence_missing": "근거 누락: 답은 맞으나 근거 접수번호가 빠지거나 틀림",
    "answer_format": "답 형식 오류: 값은 있으나 파싱 규칙을 벗어남",
    "gold_error": "평가셋 오류: 정답·근거 자체가 틀림 (평가셋 수정 대상)",
    "other": "기타",
}


def suggest_error_type(row: pd.Series) -> str:
    """자동 추정(초안). 최종 오류 유형은 사람이 판단 근거와 함께 확정한다."""
    if row.get("run_error"):
        return "other"
    if row["answer_correct"] and not row["grounded_correct"]:
        return "evidence_missing"
    if row["parse_fail"]:
        return "answer_format"
    if row["format_fail"]:
        return "tool_format"
    r5 = row.get("recall_at_5")
    if isinstance(r5, float) and not math.isnan(r5) and r5 == 0:
        return "retrieval_miss"
    if row["n_extra"] and not row["evidence_recall"]:
        return "hallucination"
    if row["subtype"] == "sum":
        return "calc_error"
    if row["subtype"] in ("count", "compare") and row["has_correction"]:
        return "correction_dup"
    if row["subtype"] in ("count", "compare"):
        return "count_error"
    return "other"


ERROR_SHEET_COLUMNS = ["case_id", "system", "qid", "qtype", "event", "market", "question",
                       "expected", "expected_evidence", "actual", "actual_evidence", "tools_used",
                       "recall_at_5", "auto_error_type", "error_type", "rationale", "fix_idea"]


def error_analysis_sheet(scored: pd.DataFrame, n: int = 20, seed: int = 42,
                         systems: list[str] | None = None) -> pd.DataFrame:
    """오답(grounded_correct=False) 중 시스템×유형으로 고르게 n건 뽑아 양식을 미리 채운다.
    error_type(확정)·rationale(판단 근거)·fix_idea는 사람이 채운다. 최소 15건 이상 작성."""
    rng = random.Random(seed)
    wrong = scored[~scored["grounded_correct"]]
    if systems:
        wrong = wrong[wrong.system.isin(systems)]
    cells = {k: list(g.index) for k, g in wrong.groupby(["system", "qtype"])}
    for v in cells.values():
        rng.shuffle(v)
    picked = []
    while len(picked) < n and any(cells.values()):
        for k in sorted(cells):
            if cells[k] and len(picked) < n:
                picked.append(cells[k].pop())
    rows = []
    for i, ix in enumerate(picked, 1):
        r = wrong.loc[ix]
        rows.append({
            "case_id": f"E{i:02d}", "system": r.system, "qid": r.qid, "qtype": r.qtype, "event": r.event,
            "market": r.market, "question": r.question, "expected": r.gold, "expected_evidence": r.gold_evidence,
            "actual": r.final_answer, "actual_evidence": r.cited, "tools_used": r.tools_used,
            "recall_at_5": r.recall_at_5, "auto_error_type": suggest_error_type(r),
            "error_type": "", "rationale": "", "fix_idea": "",
        })
    return pd.DataFrame(rows, columns=ERROR_SHEET_COLUMNS)


def load_runs(paths) -> list[dict]:
    """여러 실행 파일을 읽는다. 같은 (system, qid)가 여러 줄이면 마지막 줄 (run_qa.load_results와 같은 규칙)."""
    last: dict[tuple, dict] = {}
    for p in paths:
        with Path(p).open(encoding="utf-8") as f:
            for l in f:
                if not l.strip():
                    continue
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:  # 쓰는 중 끊긴 줄
                    continue
                last[(r.get("system"), r.get("qid"))] = r
    return list(last.values())
