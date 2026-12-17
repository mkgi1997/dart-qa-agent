"""QA 평가셋 생성·답변 파싱·채점 시험 (가짜 데이터, 키 불필요)."""
from collections import Counter

import pandas as pd
import pytest

from dartqa import qa_build as qb
from dartqa import qa_score as qs
from dartqa.collect import enrich_disclosures
from dartqa.qa_parse import extract_rcept_nos, parse_amount_krw, parse_compare, parse_count, parse_date

from fake_qa import make_fake


# ------------------------------------------------------------------ 파싱
@pytest.mark.parametrize("text,want", [
    ("2건입니다.", 2), ("답: 총 3회 공시했습니다.", 3), ("해당 기간에는 공시가 없습니다.", 0),
    ("0건", 0), ("제3회 무보증 전환사채 1건을 공시했습니다", 1), ("1회차 사채 관련 2건", 2), ("모르겠습니다", None),
])
def test_parse_count(text, want):
    assert parse_count(text) == want


@pytest.mark.parametrize("text,want", [
    ("125,000,000,000원", 125_000_000_000), ("약 1,250억 원입니다", 125_000_000_000),
    ("1조 2,500억 원", 1_250_000_000_000), ("50,000백만원", 50_000_000_000), ("1,250.5억원", 125_050_000_000),
    ("합계는 300억(100억+200억)", 30_000_000_000), ("3억 5천만 원", 350_000_000), ("2026년 3월", None),
    ("보통주식 200억원, 기타주식 0원, 합계 200억원", 20_000_000_000),          # 나눠 답하면 합계를 쓴다
    ("30,000,000,000원 (보통주식 20,000,000,000원, 기타주식 10,000,000,000원)", 30_000_000_000),
    ("총 2건, 50억원", 5_000_000_000),
])
def test_parse_amount(text, want):
    assert parse_amount_krw(text) == want


@pytest.mark.parametrize("text,want", [
    ("2026-03-04", "2026-03-04"), ("2026.3.4에 공시", "2026-03-04"), ("2026년 3월 4일입니다", "2026-03-04"),
    ("접수일 20260304", "2026-03-04"), ("없음", None),
])
def test_parse_date(text, want):
    assert parse_date(text) == want


def test_parse_compare():
    a = ["2025년 하반기(7~12월)", "2025년 하반기", "2025년 7~12월"]
    b = ["2026년 상반기(1~6월)", "2026년 상반기", "2026년 1~6월"]
    r = parse_compare("2026년 상반기 (2025년 하반기 1건, 2026년 상반기 3건)", a, b)
    assert r == {"choice": "B", "count_a": 1, "count_b": 3}
    r = parse_compare("2025년 하반기보다 2026년 상반기가 더 많습니다. 2025년 하반기: 1건, 2026년 상반기: 3건", a, b)
    assert r["choice"] == "B" and r["count_a"] == 1 and r["count_b"] == 3
    assert parse_compare("같음 (2025년 하반기 2건, 2026년 상반기 2건)", a, b)["choice"] == "tie"
    assert parse_compare("모르겠어요", a, b)["choice"] is None


def test_extract_rcept_nos():
    assert extract_rcept_nos(["20260312000123 (유상증자)", 20260312000123, "x"]) == ["20260312000123"]
    assert extract_rcept_nos(None, '{"final_answer": "2건", "evidence": ["20260101000001"]') == ["20260101000001"]


# ------------------------------------------------------------------ 정정·철회 묶음
def _disc(rows):
    base = dict(corp_code="00000001", corp_name="테스트", stock_code="000001", corp_cls="Y", flr_nm="테스트", pblntf_ty="B")
    return enrich_disclosures([{**base, **r} for r in rows])


def test_correction_grouping_and_amount():
    disc = _disc([
        dict(report_nm="주요사항보고서(유상증자결정)", rcept_no="20260105000001", rcept_dt="20260105", rm="정"),
        dict(report_nm="[기재정정]주요사항보고서(유상증자결정)", rcept_no="20260120000002", rcept_dt="20260120", rm=""),
        dict(report_nm="[기재정정]주요사항보고서(유상증자결정)", rcept_no="20260201000003", rcept_dt="20260201", rm=""),
        dict(report_nm="주요사항보고서(유상증자결정)", rcept_no="20260801000004", rcept_dt="20260801", rm=""),
        dict(report_nm="[기재정정]주요사항보고서(전환사채권발행결정)", rcept_no="20260110000005", rcept_dt="20260110", rm=""),
    ])
    major = pd.DataFrame([
        dict(rcept_no="20260105000001", amount_krw=100), dict(rcept_no="20260201000003", amount_krw=120),
        dict(rcept_no="20260801000004", amount_krw=50),
    ])
    ins = {x.canonical or x.instance_id: x for x in qb.build_event_instances(disc, major)}
    first = ins["20260105000001"]
    assert first.members == ["20260105000001", "20260120000002", "20260201000003"]
    assert first.n_corrections == 2 and first.amount_krw == 120 and first.amount_changed
    orphan = [x for x in ins.values() if x.orphan]
    assert len(orphan) == 1 and orphan[0].event == "전환사채권발행결정"
    assert len([x for x in ins.values() if not x.orphan]) == 2  # 정정은 새 건이 아님 (R1)


def test_withdrawn_and_orphan_make_combo_ambiguous():
    disc = _disc([
        dict(report_nm="주요사항보고서(전환사채권발행결정)", rcept_no="20260105000001", rcept_dt="20260105", rm="철"),
        dict(report_nm="주요사항보고서(전환사채권발행결정)", rcept_no="20260305000002", rcept_dt="20260305", rm=""),
        dict(report_nm="[기재정정]주요사항보고서(자기주식취득결정)", rcept_no="20260110000003", rcept_dt="20260110", rm=""),
        dict(report_nm="주요사항보고서(자기주식취득결정)", rcept_no="20260410000004", rcept_dt="20260410", rm=""),
    ])
    ins = qb.build_event_instances(disc, None)
    import random
    cands = qb.generate_candidates(ins, qb.make_periods("20260101", "20261130"), random.Random(0))
    h1 = [c for c in cands if c.periods[0]["key"] == "2026H1" and c.qtype == "count"]
    assert h1 == []  # 철회·고아 정정이 걸린 상반기 조합은 문항을 만들지 않음 (R3, R5)
    h2q3 = [c for c in cands if c.qtype == "count" and c.periods[0]["key"] == "2026H2"]
    assert all(c.answer["value"] == 0 for c in h2q3)


# ------------------------------------------------------------------ 생성·분할
@pytest.fixture(scope="module")
def built():
    disc, major = make_fake(n_corps=100, seed=1)
    qset, report = qb.build_qa(disc, major, seed=42)
    qb.split_dev_eval(qset, seed=42)
    return disc, major, qset, report


def test_build_counts_and_types(built):
    _, _, qset, report = built
    assert len(qset) == 200, report
    by_type = Counter(q.qtype for q in qset)
    assert by_type == {"lookup": 50, "count": 60, "sum": 40, "compare": 50}
    assert all(q.event in qb.AMOUNT_EVENTS for q in qset if q.qtype == "sum")
    assert len({q.qid for q in qset}) == 200
    keys = [(q.corp_code, q.event, tuple(p["key"] for p in q.periods)) for q in qset]
    assert len(keys) == len(set(keys))
    assert max(Counter(q.corp_code for q in qset).values()) <= 6
    assert sum(q.flags["zero_answer"] for q in qset if q.qtype == "count") <= 60 * 0.2 + 1


def test_capacity_and_quarters(built):
    disc, major, _, report = built
    cap = report["capacity"]
    assert set(cap) == set(qb.EVENTS) and cap["최대주주변경"]["needed"] == 32
    sparse = disc[disc.corp_code.isin(sorted(disc.corp_code.unique())[:25])]
    few, rep = qb.build_qa(sparse, major, seed=42)
    more, rep_q = qb.build_qa(sparse, major, seed=42, quarters=True)
    assert len(few) < 200 and rep.get("unfilled")  # 25개사로는 200문항을 못 채우고 그 사실이 보고됨
    assert len(more) > len(few)                      # 분기 단위를 쓰면 더 채워짐


def test_build_deterministic(built):
    disc, major, qset, _ = built
    again, _ = qb.build_qa(disc, major, seed=42)
    assert [q.question for q in again] == [q.question for q in qset]


def test_gold_answers_recomputed(built):
    """정답을 이벤트 건 표에서 독립적으로 다시 계산해 대조."""
    disc, major, qset, _ = built
    inst = qb.instances_frame(qb.build_event_instances(disc, major))
    ok = inst[~inst.orphan & ~inst.withdrawn & ~inst.subsidiary]
    for q in qset:
        sel = ok[(ok.corp_code == q.corp_code) & (ok.event == q.event)]
        if q.subtype in ("count", "sum", "lookup_date"):
            p = q.periods[0]
            s = sel[(sel.date >= p["begin"]) & (sel.date <= p["end"])]
            if q.subtype == "count":
                assert q.answer["value"] == len(s)
            elif q.subtype == "sum":
                assert q.answer["value"] == int(s.amount_krw.sum())
            else:
                assert q.answer["value"].replace("-", "") == s.date.min()
            want = [s.sort_values("date").canonical.iloc[0]] if q.subtype == "lookup_date" else list(s.canonical)
            assert sorted(q.gold_evidence) == sorted(want)
        elif q.subtype == "compare":
            for key, p in zip(("count_a", "count_b"), q.periods):
                assert q.answer[key] == ((sel.date >= p["begin"]) & (sel.date <= p["end"])).sum()
        # 근거 묶음의 첫 원소는 원공시, 근거는 모두 QA 기간 안 (분류기 학습 기간 제외)
        for g, c in zip(q.gold_evidence_groups, q.gold_evidence):
            assert g[0] == c and c[:8] >= "20250701"


def test_dev_eval_stratified(built):
    _, _, qset, _ = built
    assert Counter(q.split for q in qset) == {"dev": 40, "eval": 160}
    dev_types = Counter(q.qtype for q in qset if q.split == "dev")
    assert dev_types == {"lookup": 10, "count": 12, "sum": 8, "compare": 10}


def test_review_sheet(built):
    sheet = qb.review_sheet(built[2])
    assert len(sheet) == 200 and {"verdict", "note", "dart_links", "review_priority", "review_sample"} <= set(sheet.columns)
    smp = sheet[sheet.review_sample]
    assert (sheet[sheet.review_priority == "높음"].review_sample).all()
    assert (smp.qtype == "금액 합계").sum() >= 10 and (smp.qtype == "개수 집계").sum() >= 10


# ------------------------------------------------------------------ 채점
def _perfect_run(q, system="C"):
    a = q["answer"]
    st = q["subtype"]
    if st == "compare":
        pa, pb = q["periods"]
        win = {"A": pa["label"], "B": pb["label"], "tie": "같음"}[a["choice"]]
        text = f"{win} ({pa['label']} {a['count_a']}건, {pb['label']} {a['count_b']}건)"
    elif st in ("sum", "lookup_amount"):
        text = f"{a['value']:,}원"
    elif st == "count":
        text = f"{a['value']}건"
    else:
        text = a["value"]
    return {"qid": q["qid"], "system": system, "final_answer": text, "evidence": list(q["gold_evidence"]),
            "retrieved": [list(q["gold_evidence"])[:5]], "tool_calls": [{"tool": "list_disclosures", "format_status": "ok"}],
            "latency_s": 1.0}


def test_score_perfect_and_broken(built):
    qdicts = [q.to_dict() for q in built[2]]
    runs = [_perfect_run(q) for q in qdicts]
    # 시스템 A: 숫자는 맞지만 근거를 비움 / 정정 공시 접수번호만 인용해도 정답이어야 함
    runs_a = []
    for q in qdicts:
        r = _perfect_run(q, "A")
        r["evidence"] = [] if q["qtype"] != "lookup" else [g[-1] for g in q["gold_evidence_groups"]]
        r["retrieved"] = [["99999999999999"] * 5]
        r["tool_calls"] = []
        runs_a.append(r)
    sc = qs.score_runs(qdicts, runs + runs_a, split="eval")
    summ = qs.summarize(sc).set_index("system")
    assert summ.loc["C", "grounded_acc"] == 1.0 and summ.loc["C", "answer_acc"] == 1.0
    assert summ.loc["C", "recall_at_5"] == 1.0 and summ.loc["C", "n"] == 160
    assert summ.loc["A", "answer_acc"] == 1.0
    look = sc[(sc.system == "A") & (sc.qtype == "lookup")]
    assert look.grounded_correct.all()  # 정정 공시 번호 인용 = 정답 (R6)
    nonzero = sc[(sc.system == "A") & (sc.qtype != "lookup") & ~sc.zero_answer]
    assert not nonzero.grounded_correct.any()
    assert summ.loc["A", "recall_at_5"] == 0.0
    assert qs.mcnemar(sc, "A", "C")["b_only"] == (~sc[sc.system == "A"].grounded_correct).sum()


def test_score_rules_edge_cases(built):
    q = next(q.to_dict() for q in built[2] if q.subtype == "sum")
    g = q["answer"]["value"]
    near = {"qid": q["qid"], "system": "X", "final_answer": f"약 {g * 1.004 / 1e8:.0f}억 원",
            "evidence": q["gold_evidence"] + ["11111111111111"]}
    r = qs.score_one(q, near)
    assert r["answer_correct"] == (abs(round(g * 1.004 / 1e8) * 1e8 - g) <= 0.005 * g)
    assert not r["grounded_correct"]  # 엉뚱한 접수번호 인용 → 근거 불일치
    zero = next(q.to_dict() for q in built[2] if q.flags["zero_answer"])
    ok = qs.score_one(zero, {"qid": zero["qid"], "system": "X", "final_answer": "0건", "evidence": []})
    assert ok["grounded_correct"] and pd.isna(ok["recall_at_5"])
    bad = qs.score_one(zero, {"qid": zero["qid"], "system": "X", "final_answer": "없습니다", "evidence": ["11111111111111"]})
    assert bad["answer_correct"] and not bad["grounded_correct"]


def test_breakdowns_and_error_sheet(built):
    qset = built[2]
    for i, q in enumerate(qset):
        q.doc_len_chars = 1000 + 37 * i if not q.flags["zero_answer"] else None
    qdicts = [q.to_dict() for q in qset]
    runs = []
    for i, q in enumerate(qdicts):
        r = _perfect_run(q, "C")
        if i % 3 == 0:
            r["final_answer"] = "잘 모르겠습니다"
        runs.append(r)
        r2 = _perfect_run(q, "A")
        if i % 2 == 0:
            r2["final_answer"] = "1234건"
        runs.append(r2)
    sc = qs.score_runs(qdicts, runs, split="eval")
    tabs = qs.all_breakdowns(sc)
    assert set(tabs) == set(qs.BREAKDOWNS)
    t = tabs["질문 유형"]
    assert t["n"].sum() == 160 and "grounded_acc|A" in t.columns and "grounded_acc|C" in t.columns
    assert set(tabs["공시 길이"].index) <= {"짧음", "중간", "김", "근거없음(0건)"}
    sheet = qs.error_analysis_sheet(sc, n=20)
    assert len(sheet) == 20 and list(sheet.columns) == qs.ERROR_SHEET_COLUMNS
    assert set(sheet.system) == {"A", "C"} and sheet.auto_error_type.isin(list(qs.ERROR_TYPES)).all()
    assert (sheet[sheet.system == "C"].auto_error_type == "answer_format").all()


@pytest.mark.parametrize("word,pair,want", [
    ("카카오", "이/가", "카카오가"), ("셀트리온", "이/가", "셀트리온이"), ("가짜기업21", "은/는", "가짜기업21은"),
    ("가짜기업02", "은/는", "가짜기업02는"), ("HLB", "은/는", "HLB는"), ("2025년 하반기(7~12월)", "과/와", "2025년 하반기(7~12월)와"),
    ("2026년 7월", "으로/로", "2026년 7월로"), ("조달 금액(자금조달 목적별 금액 합계)", "을/를", "조달 금액(자금조달 목적별 금액 합계)을"),
])
def test_josa(word, pair, want):
    assert qb.josa(word, pair) == want


def test_cli_end_to_end(tmp_path):
    """가짜 데이터로 build_qa.py → 가짜 실행 기록 → score_qa.py 전체 흐름."""
    import importlib.util, json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]

    def load(name):
        spec = importlib.util.spec_from_file_location(name, root / "scripts" / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    assert load("build_qa").main(["--fake", "--data-dir", str(tmp_path)]) == 0
    qa = [json.loads(l) for l in (tmp_path / "qa_fake" / "qa_all.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(qa) == 200
    runs = tmp_path / "C.jsonl"
    runs.write_text("\n".join(json.dumps(_perfect_run(q), ensure_ascii=False) for q in qa), encoding="utf-8")
    out = tmp_path / "res"
    assert load("score_qa").main(["--questions", str(tmp_path / "qa_fake" / "qa_all.jsonl"),
                                  "--runs", str(runs), "--out", str(out)]) == 0
    s = pd.read_csv(out / "summary.csv")
    assert s.loc[0, "grounded_acc"] == 1.0 and s.loc[0, "n"] == 160
    for f in ("scored.csv", "breakdown_qtype.csv", "breakdown_market.csv", "error_analysis.csv", "mcnemar.csv"):
        assert (out / f).exists()


def test_run_qa_record_format(built):
    """run_qa.py가 쓰는 기록 형식(answer, sec, retrieved=dict, tool_calls.result 문자열)을 그대로 채점."""
    q = next(q.to_dict() for q in built[2] if q.subtype == "count" and len(q.gold_evidence) >= 1)
    g = q["gold_evidence"]
    rag = {"qid": q["qid"], "system": "A", "answer": f"{q['answer']['value']}회입니다", "evidence": g,
           "status": "answered", "format_failures": 0, "sec": 3.2,
           "retrieved": [{"rank": i + 1, "rcept_no": r, "chunk_id": f"{r}-0", "score": 1.0} for i, r in enumerate(g)]}
    r = qs.score_one(q, rag)
    assert r["grounded_correct"] and r["recall_at_5"] == 1.0 and r["latency_s"] == 3.2 and r["n_tool_calls"] == 0
    rendered = str({"results": [{"rcept_no": "11111111111111"}] * 5 + [{"rcept_no": x} for x in g]})
    agent = {"qid": q["qid"], "system": "C", "answer": "", "evidence": [], "status": "format_fail", "format_failures": 2,
             "sec": 9.0, "n_tool_calls": 1,
             "tool_calls": [{"step": 1, "tool": "search_disclosure", "arguments": {}, "error": None, "result": rendered}]}
    r = qs.score_one(q, agent)
    assert r["format_fail"] and not r["answer_correct"] and r["recall_at_5"] == 0.0 and r["n_tool_calls"] == 1


def test_load_runs_last_line_wins(tmp_path):
    import json
    p = tmp_path / "C.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in [
        {"qid": "q001", "system": "C", "status": "error", "answer": ""},
        {"qid": "q001", "system": "C", "status": "answered", "answer": "2건"}]) + "\n{broken", encoding="utf-8")
    runs = qs.load_runs([p])
    assert len(runs) == 1 and runs[0]["answer"] == "2건"
