import sys
from pathlib import Path

import pandas as pd

import fake_dart

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_select_companies(tmp_path, monkeypatch):
    import collect_dart
    import select_companies

    monkeypatch.setenv("DART_API_KEY", "TESTKEY")
    monkeypatch.setattr("dartqa.dart_client.requests.Session", fake_dart.FakeSession)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    assert collect_dart.main(["corpcodes", "--data-dir", str(tmp_path), "--min-interval", "0"]) == 0
    mc = pd.DataFrame({"종목코드": ["005930", "123456", "654321"], "종목명": ["삼성전자", "가나바이오", "다라스팩1호"],
                       "시장구분": ["KOSPI", "KOSDAQ GLOBAL", "KOSDAQ"], "시가총액": ["400,000,000", "1,000", "500"]})
    mc.to_csv(tmp_path / "marcap.csv", index=False, encoding="cp949")
    assert select_companies.main(["--data-dir", str(tmp_path), "--marcap-csv", str(tmp_path / "marcap.csv"),
                                  "--n-kospi", "1", "--n-kosdaq", "1", "--n-event", "5"]) == 0
    out = pd.read_csv(tmp_path / "companies.csv", dtype=str)
    assert "다라스팩1호" not in set(out["corp_name"])  # 스팩 제외
    assert set(out["market"]) == {"KOSPI", "KOSDAQ"}
    assert out["corp_code"].is_unique

    # 선정 결과로 전체 수집 CLI 실행
    assert collect_dart.main(["all", "--data-dir", str(tmp_path), "--min-interval", "0"]) == 0
    assert collect_dart.main(["stats", "--data-dir", str(tmp_path)]) == 0
