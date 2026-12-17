import pandas as pd
import pytest

from dartqa import collect
from dartqa.dart_client import AuthError, DailyLimitReached, DartClient
from dartqa.doc_text import xml_to_text, zip_to_text
from dartqa.major_reports import parse_amount

from fake_dart import SAMPLE_DOC, FakeSession


def client(tmp_path, **kw):
    sess = FakeSession(**{k: kw.pop(k) for k in ("fail_first", "limit_after") if k in kw})
    return DartClient("TESTKEY", tmp_path / "cache", min_interval=0, session=sess, **kw), sess


def test_cache_prevents_repeat_calls(tmp_path):
    c, s = client(tmp_path)
    p = {"corp_code": "00126380", "bgn_de": "20240101", "end_de": "20241231", "pblntf_ty": "B", "page_no": 1, "page_count": 100}
    a = c.get_json("list.json", p)
    b = c.get_json("list.json", p)
    assert a == b and len(s.calls) == 1 and c.cache_hits == 1
    assert "TESTKEY" not in str(list((tmp_path / "cache").rglob("*")))  # 키가 파일명에 남지 않음


def test_no_data_is_cached(tmp_path):
    c, s = client(tmp_path)
    p = {"corp_code": "00999001", "bgn_de": "20240101", "end_de": "20241231"}
    assert c.get_json("piicDecsn.json", p)["status"] == "013"
    c.get_json("piicDecsn.json", p)
    assert len(s.calls) == 1


def test_retry_on_server_error(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    c, s = client(tmp_path, fail_first=2)
    c.get_zip("corpCode.xml", {})
    assert len(s.calls) == 3


def test_limit_raises_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    c, _ = client(tmp_path)
    collect.fetch_corp_codes(c, tmp_path / "corp.csv")
    comp = pd.DataFrame({"corp_code": ["00126380", "00999001"]})
    disc = collect.fetch_disclosures(c, comp, tmp_path / "disc.csv")
    manifest = collect.select_documents(disc)

    # 3번째 원문 요청부터 한도 초과 → 진행 상황이 저장되고 예외
    c2, _ = client(tmp_path, limit_after=2)
    with pytest.raises(DailyLimitReached):
        collect.fetch_documents(c2, manifest, tmp_path / "docs.csv")
    saved = pd.read_csv(tmp_path / "docs.csv", dtype=str)
    assert (saved["status"] == "ok").sum() == 2

    # 다음 날: 같은 매니페스트로 이어받기, 이미 받은 2건은 재요청하지 않음
    c3, s3 = client(tmp_path)
    done = collect.fetch_documents(c3, saved, tmp_path / "docs.csv")
    assert set(done["status"]) <= {"ok", "missing"}
    assert len(s3.calls) == len(manifest) - 2


def test_local_daily_limit(tmp_path):
    c, _ = client(tmp_path, daily_limit=1)
    c.get_zip("corpCode.xml", {})
    with pytest.raises(DailyLimitReached):
        c.get_json("list.json", {"corp_code": "00126380", "bgn_de": "20240101", "end_de": "20240131", "page_no": 1, "page_count": 100})


def test_auth_error(tmp_path):
    c, s = client(tmp_path)
    s.get = lambda *a, **k: __import__("fake_dart").FakeResponse(b'{"status":"010","message":"\xeb\xaf\xb8\xeb\x93\xb1\xeb\xa1\x9d"}')
    with pytest.raises(AuthError):
        c.get_json("list.json", {"x": 1})


def test_full_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    c, _ = client(tmp_path)
    corp = collect.fetch_corp_codes(c, tmp_path / "corp.csv")
    assert len(corp) == 3  # 비상장(공백 종목코드) 제외
    comp = pd.DataFrame({"corp_code": ["126380", "00999001"]})  # 앞자리 0이 빠져도 복원
    disc = collect.fetch_disclosures(c, comp, tmp_path / "disc.csv")
    assert disc["rcept_no"].is_unique
    assert set(disc["split"].dropna()) == {"train", "valid", "test"}
    assert {"유상증자결정", "전환사채권발행결정", "자기주식취득결정", "단일판매·공급계약체결", "최대주주변경", "기타"} <= set(disc["label"])
    corr = disc[disc["report_nm"].str.startswith("[기재정정]")]
    assert corr["is_correction"].all()
    assert disc[disc["rm"] == "유정"]["later_corrected"].all()

    major = collect.fetch_major_reports(c, comp, tmp_path / "major.csv")
    amounts = major.set_index("endpoint")["amount_krw"].groupby(level=0).first()
    assert amounts["piicDecsn.json"] == 3_500_000
    assert amounts["cvbdIsDecsn.json"] == 30_000_000_000
    assert amounts["tsstkAqDecsn.json"] == 10_000_000_000

    man = collect.select_documents(disc, other_ratio=1.0)
    n_ev = (disc["label"] != "기타").sum()
    assert (man["label"] != "기타").sum() == n_ev
    assert man["doc_priority"].is_monotonic_increasing  # 이벤트 먼저
    done = collect.fetch_documents(c, man, tmp_path / "docs.csv")
    assert "missing" in set(done["status"]) and "ok" in set(done["status"])
    z = c.cache_dir / done[done["status"] == "ok"]["zip_path"].iloc[0]
    text = zip_to_text(z)
    assert "운영자금 (원) | 5,000,000,000" in text


def test_xml_to_text():
    t = xml_to_text(SAMPLE_DOC)
    assert "1. 신주의 종류와 수 | 보통주식 (주) | 1,000,000" in t
    assert "주주배정후 실권주 일반공모 & 기타" in t
    assert "주요사항보고서(유상증자 결정)" in t
    assert "주요사항보고서(유상증자 결정)" not in xml_to_text(SAMPLE_DOC, drop_cover=True)


@pytest.mark.parametrize("v,n", [("1,000", 1000), ("-", None), ("", None), (None, None), ("(2,000)", -2000), ("12.0", 12)])
def test_parse_amount(v, n):
    assert parse_amount(v) == n


def test_date_windows():
    w = collect.date_windows("20240101", "20261130", 12)
    assert w == [("20240101", "20241231"), ("20250101", "20251231"), ("20260101", "20261130")]
    assert collect.date_windows("20230101", "20231231", 3)[1] == ("20230401", "20230630")
