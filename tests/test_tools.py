from dartqa.protocol import TOOL_SPECS
from dartqa.tools import ALL_TOOLS, DisclosureDB, Toolbox, safe_calc
from fake_corpus import corpus, resources, tokenizer  # noqa: F401
import pytest


def test_list_disclosures_count_and_filter(resources):
    db = DisclosureDB(resources.disclosures, resources.bm25, event_source="title")   # 비교 실험용 설정
    r = db.list_disclosures("가나바이오", "2024-01-01", "2026-11-30")
    assert r["count"] == 4 and r["items"][0].split()[1] == "2025-02-10"
    r = db.list_disclosures("(주)가나바이오", "2026-01-01", "2026-12-31", event_type="유상증자")
    assert r["count"] == 2   # 원공시 + 기재정정 (정정 묶기는 모델/평가 몫)
    assert db.list_disclosures("없는회사", "2026-01-01", "2026-12-31")["error"]
    assert "allowed" in db.list_disclosures("가나바이오", "2026-01-01", "2026-12-31", event_type="합병")


def test_search_disclosure(resources):
    r = resources.db().search_disclosure("계약금액", corp_name="삼성전자", top_k=2)
    assert r["results"][0]["rcept_no"] == "20250515000004"
    assert set(r["results"][0]) >= {"rcept_no", "date", "corp_name", "title", "chunk"}


def test_classify_event_title_rule(resources):
    db = resources.db()
    assert db.classify_event(rcept_no="20261002000003")["label"] == "전환사채권발행결정"
    assert db.classify_event(text="최대주주 변경\n변경 전 최대주주 | 김철수")["label"] == "최대주주변경"
    assert db.classify_event(text="분기배당 1주당 361원")["label"] == "기타"
    assert "error" in db.classify_event(rcept_no="20250210000009")   # 원문 없음


def test_custom_classifier(resources):
    class Fake:
        name = "fake_lr"
        def predict(self, text):
            return "유상증자결정", 0.81
    db = DisclosureDB(resources.disclosures, resources.bm25, Fake(), resources.proc.cached_text)
    r = db.classify_event(rcept_no="20260301000007")
    assert r == {"label": "유상증자결정", "prob": 0.81, "classifier": "fake_lr", "input": "rcept_no", "rcept_no": "20260301000007"}


def test_calculator():
    assert DisclosureDB.calculator("15,000,000,000 + 8000000000")["result"] == 23000000000
    assert DisclosureDB.calculator("523 / 4180 * 100")["result"] == pytest.approx(12.51196, rel=1e-4)
    assert "error" in DisclosureDB.calculator("__import__('os')")
    assert "error" in DisclosureDB.calculator("1/0")
    with pytest.raises(ValueError):
        safe_calc("2**10")


def test_toolbox_c1_and_event_source(resources):
    c1 = Toolbox(resources.db(), [t for t in ALL_TOOLS if t != "classify_event"])
    assert "classify_event" not in c1.specs
    assert "error" in c1.call("classify_event", {"text": "x"})
    tb = Toolbox(resources.db())                                            # 기본: 필터 꺼짐
    assert resources.db().event_source is None
    assert "error" in resources.db().list_disclosures("가나바이오", "2026-01-01", "2026-12-31", event_type="유상증자")
    assert "event_type" not in tb.specs["list_disclosures"]["parameters"]
    assert "event_type" in TOOL_SPECS["list_disclosures"]["parameters"]  # 원본 명세는 그대로
    assert "error" in tb.call("list_disclosures", {"corp_name": "x"})      # 인자 오류도 예외 대신 error
    big = tb.render({"items": ["가" * 100] * 100})
    assert len(big) <= tb.max_result_chars + 10
    assert len(tb.render({"items": ["가" * 100] * 100}, "list_disclosures")) <= Toolbox.MAX_CHARS["list_disclosures"] + 10


def test_classify_event_batch(resources):
    db = resources.db()
    r = db.classify_event(rcept_nos=["20261002000003", "20250210000009", "20261002000003"])
    assert r["input"] == "rcept_nos" and len(r["results"]) == 2          # 중복 제거
    assert r["results"][0]["label"] == "전환사채권발행결정"
    assert "error" in r["results"][1]                                     # 원문 없음은 항목별 오류
    from dartqa.protocol import judge
    ok = judge('{"tool": "classify_event", "arguments": {"rcept_nos": ["20261002000003"]}}')
    assert ok["category"] == "ok"
    assert judge('{"tool": "classify_event", "arguments": {"rcept_nos": ["2026"]}}')["category"] == "bad_arg"
    assert judge('{"tool": "classify_event", "arguments": {"rcept_nos": []}}')["category"] == "missing_arg"


def test_search_within_one_disclosure(resources):
    db = resources.db()
    r = db.search_disclosure("계약금액", rcept_no="20250515000004")
    assert r["results"] and all(x["rcept_no"] == "20250515000004" for x in r["results"])
    assert "error" in db.search_disclosure("계약금액", rcept_no="20990101000001")


def test_classify_event_period(resources):
    db = resources.db()
    r = db.classify_event(corp_name="가나바이오", start_date="2024-01-01", end_date="2026-11-30")
    assert r["input"] == "period" and r["n_disclosures"] == 4
    assert r["n_classified"] + r["n_no_text"] == r["n_disclosures"]
    assert all(len(x.split()) >= 5 for x in r["events"])
    assert all("기타" not in x.split()[-2] for x in r["events"])
    assert "error" in db.classify_event(corp_name="없는회사")
    from dartqa.protocol import judge
    assert judge('{"tool": "classify_event", "arguments": {"corp_name": "가나바이오", "start_date": "2026-01-01"}}')["category"] == "ok"
    assert "14자리" in judge('{"tool": "search_disclosure", "arguments": {"query": "x", "rcept_no": "20260721"}}')["detail"]


def test_corrections_after():
    import pandas as pd
    t = "주요사항보고서(전환사채권발행결정)"
    d = pd.DataFrame({
        "corp_name": ["가"] * 5, "rcept_no": ["20250101000001", "20250201000001", "20250301000001", "20250401000001", "20250501000001"],
        "rcept_dt": ["20250101", "20250201", "20250301", "20250401", "20250501"],
        "report_nm": [t, "[기재정정]" + t, "[기재정정]" + t, t, "[기재정정]" + t],
        "base_title": [t] * 5, "is_correction": ["False", "True", "True", "False", "True"]})
    db = DisclosureDB(d)
    assert [x.split()[0] for x in db.corrections_after("20250101000001")] == ["20250201000001", "20250301000001"]
    assert len(db.corrections_after("20250401000001")) == 1
    assert db.corrections_after("20250201000001") == []


def test_redundant_tool_name_key():
    from dartqa.protocol import judge
    j = judge('{"tool": "calculator", "arguments": {"expression": "1+1"}, "tool_name": "calculator"}')
    assert j["category"] == "ok_wrapped" and j["action"] == "calculator" and "tool_name" not in j["obj"]
    assert judge('{"tool": "calculator", "arguments": {"expression": "1+1"}, "tool_name": "x"}')["category"] == "bad_schema"


def test_classify_period_event_type(resources):
    db = resources.db()
    allr = db.classify_event(corp_name="가나바이오", start_date="2024-01-01", end_date="2026-11-30")
    r = db.classify_event(corp_name="가나바이오", start_date="2024-01-01", end_date="2026-11-30", event_type="유상증자")
    assert r["event_type"] == "유상증자결정" and r["count"] == len(r["events"])
    assert all("유상증자결정" in x for x in r["events"]) and r["count"] <= len(allr["events"])
    assert "error" in db.classify_event(corp_name="가나바이오", event_type="합병")
