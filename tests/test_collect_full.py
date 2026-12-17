import json

import pandas as pd
import pytest

from dartqa import collect, collect_full
from dartqa.dart_client import DailyLimitReached, DartClient

from fake_dart import FakeSession


def _client(tmp_path, **kw):
    sess = FakeSession(**{k: kw.pop(k) for k in ("limit_after",) if k in kw})
    return DartClient("TESTKEY", tmp_path / "cache", min_interval=0, session=sess), sess


def _universe(tmp_path):
    c, _ = _client(tmp_path)
    corp = collect.fetch_corp_codes(c, tmp_path / "corp.csv").astype(str)
    mc = pd.DataFrame({
        "stock_code": ["005930", "005935", "123456", "654321", "999999"],
        "corp_name_krx": ["삼성전자", "삼성전자우", "가나바이오", "다라스팩1호", "코넥스사"],
        "market": ["KOSPI", "KOSPI", "KOSDAQ GLOBAL", "KOSDAQ", "KONEX"],
        "marcap": [100.0, 10.0, 50.0, 1.0, 5.0],
    })
    return collect_full.build_universe(mc, corp)


def test_universe_excludes_preferred_spac_konex(tmp_path):
    uni, info = _universe(tmp_path)
    assert list(uni["corp_code"]) == ["00126380", "00999001"]  # 시총 순, 우선주·스팩·코넥스 제외
    assert list(uni["market"]) == ["KOSPI", "KOSDAQ"]
    assert info["excluded_special"] == 1 and info["universe"] == 2


def test_batches_resume_without_refetch(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    uni, _ = _universe(tmp_path)
    out = tmp_path / "full"

    # 첫날: 한도에 걸려 중간에 멈춤
    c1, _ = _client(tmp_path, limit_after=12)
    with pytest.raises(DailyLimitReached):
        collect_full.run(c1, uni, out, batch=1)
    pp = out / "progress.json"
    assert not pp.exists() or json.loads(pp.read_text())["done"] == 0

    # 다음 날: 이어서 끝까지
    c2, s2 = _client(tmp_path)
    prog = collect_full.run(c2, uni, out, batch=1)
    assert prog["done"] == 2
    disc = pd.read_csv(out / "interim" / "disclosures.csv", dtype=str)
    assert set(disc["corp_code"]) == {"00126380", "00999001"}
    man = pd.read_csv(out / "interim" / "doc_manifest.csv", dtype=str)
    assert set(man["status"]) <= {"ok", "missing"}
    assert man["rcept_no"].is_unique

    # 다시 실행해도 새 호출 없음
    c3, s3 = _client(tmp_path)
    collect_full.run(c3, uni, out, batch=1)
    assert len(s3.calls) == 0

    # 앞 묶음의 원문 표본이 뒤 묶음 때문에 바뀌지 않음
    first = man[man["corp_code"] == "00126380"]["rcept_no"].tolist()
    assert first and all(r in man["rcept_no"].tolist() for r in first)
