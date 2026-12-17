"""오류 자동 분류 시험 (가짜 문항·실행 기록)."""
import json

import pandas as pd

from dartqa import error_analysis as ea
from dartqa import qa_score as qs


def _q(qid, subtype, answer, groups, periods, event="유상증자결정", qtype=None):
    return {"qid": qid, "qtype": qtype or subtype, "subtype": subtype, "event": event, "corp_code": "001",
            "corp_name": "가나", "market": "KOSDAQ", "question": "?", "answer": answer,
            "gold_evidence": [r for g in groups for r in g], "gold_evidence_groups": groups,
            "periods": periods, "flags": {"has_correction": False, "zero_answer": False},
            "doc_len_chars": 100.0, "split": "dev"}


P1 = [{"key": "H1", "label": "2026년 상반기", "begin": "20260101", "end": "20260630", "aliases": []}]


def _cls_result(events, corrections=()):
    return json.dumps({"input": "period", "events": list(events), "corrections": list(corrections)}, ensure_ascii=False)


def _meta():
    return pd.DataFrame([
        {"rcept_no": "20260110000001", "corp_code": "001", "corp_name": "가나", "label": "유상증자결정", "rcept_dt": "20260110", "is_correction": "False", "report_nm": "x"},
        {"rcept_no": "20260120000002", "corp_code": "001", "corp_name": "가나", "label": "유상증자결정", "rcept_dt": "20260120", "is_correction": "True", "report_nm": "[기재정정]x"},
        {"rcept_no": "20260301000003", "corp_code": "001", "corp_name": "가나", "label": "유상증자결정", "rcept_dt": "20260301", "is_correction": "False", "report_nm": "x"},
        {"rcept_no": "20260305000009", "corp_code": "999", "corp_name": "다라", "label": "유상증자결정", "rcept_dt": "20260305", "is_correction": "False", "report_nm": "x"},
    ]).set_index("rcept_no")


def test_tags_count_and_format_and_corp():
    qa = _q("q1", "count", {"value": 2, "text": "2건"}, [["20260110000001", "20260120000002"], ["20260301000003"]], P1)
    qb = _q("q2", "count", {"value": 2, "text": "2건"}, [["20260110000001"], ["20260301000003"]], P1)
    qc = _q("q3", "count", {"value": 1, "text": "1건"}, [["20260301000003"]], P1)
    ev = ["20260110000001 2026-01-10 주요사항보고서(유상증자결정) 유상증자결정 0.99",
          "20260301000003 2026-03-01 주요사항보고서(유상증자결정) 유상증자결정 0.99"]
    runs = [
        # 도구는 2건을 줬는데 정정까지 세어 3건 → correction_dup, tool_count_ok
        {"qid": "q1", "system": "C", "answer": "3건", "evidence": ["20260110000001", "20260120000002", "20260301000003"],
         "status": "answered", "tool_calls": [{"tool": "classify_event", "arguments": {}, "result": _cls_result(ev)}]},
        {"qid": "q2", "system": "C", "answer": "", "evidence": [], "status": "format_fail", "format_failures": 2,
         "tool_calls": []},
        {"qid": "q3", "system": "C", "answer": "1건", "evidence": ["20260305000009"], "status": "answered",
         "tool_calls": [{"tool": "search_disclosure", "arguments": {}, "result": "20260305000009"}]},
    ]
    qsl = [qa, qb, qc]
    scored = qs.score_runs(qsl, runs, split="dev")
    cases = ea.tag_errors(qsl, runs, scored, _meta()).set_index("qid")
    assert cases.loc["q1", "auto_type"] == "correction_dup" and cases.loc["q1", "tool_count_ok"]
    assert cases.loc["q2", "auto_type"] == "tool_format"
    assert cases.loc["q3", "auto_type"] == "evidence_missing"  # 숫자는 맞고 다른 회사 인용
    assert cases.loc["q3", "extra_other_corp"] == 1
    tc = ea.tool_count_check(qsl, runs, scored, "C")
    assert tc.set_index("qid").loc["q1", "tool_ok"]


def test_labels_override_and_tables():
    q = _q("q1", "lookup_amount", {"value": 48000000000, "text": "48,000,000,000원"}, [["20260110000001"]], P1)
    runs = [{"qid": "q1", "system": "C", "answer": "100,000,000,000원", "evidence": ["20260110000001"], "status": "answered",
             "tool_calls": [{"tool": "search_disclosure", "arguments": {}, "result": "20260110000001 운영자금 (원) | 48,000,000,000"}]}]
    scored = qs.score_runs([q], runs, split="dev")
    cases = ea.tag_errors([q], runs, scored, _meta())
    assert cases.iloc[0]["auto_type"] == "hallucination" and cases.iloc[0]["gold_value_seen"]
    lab = pd.DataFrame([{"system": "C", "qid": "q1", "error_type": "extraction_error", "rationale": "r", "fix_idea": ""}])
    cases = ea.tag_errors([q], runs, scored, _meta(), lab)
    assert cases.iloc[0]["final_type"] == "extraction_error" and cases.iloc[0]["rationale"] == "r"
    assert ea.type_table(cases).loc["extraction_error", "합계"] == 1
