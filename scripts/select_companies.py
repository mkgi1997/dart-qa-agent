"""수집 대상 기업 선정 → DATA/companies.csv

기준 (수집 기간 이전 정보만 사용해 미래 정보가 섞이지 않게 함):
  1) 대형주 축: 2023-12-28(2023년 마지막 거래일) 시가총액 기준 KOSPI 상위 --n-kospi, KOSDAQ 상위 --n-kosdaq
     - KRX 정보데이터시스템 [12001] 전종목 시세 CSV(해당일)를 --marcap-csv 로 넣는다.
  2) 이벤트 축: 2023년 주요사항보고서(B) 중 5개 이벤트 공시가 많은 기업 상위 --n-event (1과 중복 제외)
     - 대형주는 유상증자·전환사채·최대주주변경이 드물어 라벨이 한쪽으로 쏠리므로 보충한다.
     - 기본 60개사(총 130개사): QA 200문항에서 최대주주변경·전환사채 문항이 모자라지 않게 30에서 늘렸다.
  공통 제외: 스팩, 리츠, 선박투자회사 등 이벤트 구조가 다른 특수 법인

시가총액 CSV가 없으면 이벤트 축만으로 KOSPI/KOSDAQ 절반씩 고른다(리포트에 명시할 것).
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dartqa.collect import date_windows, iter_list_pages  # noqa: E402
from dartqa.config import data_dir, get_api_key  # noqa: E402
from dartqa.dart_client import DartClient  # noqa: E402
from dartqa.labels import OTHER, label_title  # noqa: E402

EXCLUDE_NAME = ("스팩", "기업인수목적", "리츠", "REIT", "선박투자", "인프라투융자")
REF_DATE = "20231228"


def load_marcap(path: Path) -> pd.DataFrame:
    """KRX [12001] CSV(cp949) → stock_code, corp_name_krx, market, marcap"""
    for enc in ("cp949", "utf-8-sig", "utf-8"):
        try:
            df = pd.read_csv(path, encoding=enc, dtype=str)
            break
        except UnicodeDecodeError:
            continue
    col = {"종목코드": "stock_code", "종목명": "corp_name_krx", "시장구분": "market", "시가총액": "marcap"}
    df = df.rename(columns=col)[list(col.values())]
    df["marcap"] = pd.to_numeric(df["marcap"].str.replace(",", ""), errors="coerce")
    df["stock_code"] = df["stock_code"].str.zfill(6)
    df["market"] = df["market"].str.replace("KOSDAQ GLOBAL", "KOSDAQ")  # 코스닥 글로벌 세그먼트 포함
    return df


def event_counts_2023(client: DartClient) -> pd.DataFrame:
    rows = []
    for cls in ("Y", "K"):
        for b, e in date_windows("20230101", "20231231", 3):  # 고유번호 없이 조회할 때는 3개월 이내
            for it in iter_list_pages(client, {"bgn_de": b, "end_de": e, "pblntf_ty": "B", "corp_cls": cls}):
                rows.append({"corp_code": it["corp_code"], "corp_cls": cls, "label": label_title(it["report_nm"])})
    df = pd.DataFrame(rows)
    ev = df[df["label"] != OTHER]
    cnt = ev.groupby(["corp_code", "corp_cls"]).agg(
        n_event_2023=("label", "size"),
        event_kinds_2023=("label", lambda s: "|".join(f"{k}:{v}" for k, v in Counter(s).most_common())),
    )
    return cnt.reset_index()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--marcap-csv", default=None, help=f"KRX 전종목 시세 CSV ({REF_DATE})")
    ap.add_argument("--n-kospi", type=int, default=40)
    ap.add_argument("--n-kosdaq", type=int, default=30)
    ap.add_argument("--n-event", type=int, default=60)  # 12/1: 30→60 (QA 200문항의 최대주주변경·CB 확보)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data = data_dir(a.data_dir)
    corp = pd.read_csv(data / "interim" / "corp_codes.csv", dtype=str)
    corp = corp[~corp["corp_name"].str.contains("|".join(EXCLUDE_NAME), regex=True)]
    client = DartClient(get_api_key(), data / "raw" / "dart_cache")
    ev = event_counts_2023(client).merge(corp[["corp_code", "corp_name", "stock_code"]], on="corp_code")

    picked = []
    if a.marcap_csv:
        mc = load_marcap(Path(a.marcap_csv)).merge(corp[["corp_code", "corp_name", "stock_code"]], on="stock_code")
        for market, n in (("KOSPI", a.n_kospi), ("KOSDAQ", a.n_kosdaq)):
            top = mc[mc["market"] == market].nlargest(n, "marcap")
            picked.append(top.assign(selection="marcap_top", corp_cls={"KOSPI": "Y", "KOSDAQ": "K"}[market]))
        chosen = set(pd.concat(picked)["corp_code"])
        rest = ev[~ev["corp_code"].isin(chosen)].sort_values(["n_event_2023", "corp_code"], ascending=[False, True])
        picked.append(rest.head(a.n_event).assign(selection="event_active"))
    else:
        logging.warning("시가총액 CSV 없음 → 이벤트 축만으로 선정합니다.")
        half = (a.n_kospi + a.n_kosdaq + a.n_event) // 2
        for cls in ("Y", "K"):
            g = ev[ev["corp_cls"] == cls].sort_values(["n_event_2023", "corp_code"], ascending=[False, True])
            picked.append(g.head(half).assign(selection="event_active"))

    out = pd.concat(picked, ignore_index=True)
    out = out.merge(ev[["corp_code", "n_event_2023", "event_kinds_2023"]], on="corp_code", how="left", suffixes=("", "_ev"))
    for c in ("n_event_2023", "event_kinds_2023"):
        if f"{c}_ev" in out:
            out[c] = out[c].fillna(out.pop(f"{c}_ev"))
    out["market"] = out["corp_cls"].map({"Y": "KOSPI", "K": "KOSDAQ"})
    out["n_event_2023"] = out["n_event_2023"].fillna(0).astype(int)
    cols = ["corp_code", "corp_name", "stock_code", "market", "selection", "marcap", "n_event_2023", "event_kinds_2023"]
    out = out.reindex(columns=cols).drop_duplicates("corp_code")
    out.to_csv(data / "companies.csv", index=False, encoding="utf-8-sig")
    print(out.groupby(["market", "selection"]).size())
    print(f"→ {data / 'companies.csv'} ({len(out)}개사)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
