"""OpenDART 수집 CLI.

사용 예 (저장소 루트에서):
  export DART_API_KEY=...            # Colab: os.environ["DART_API_KEY"] = userdata.get("DART_API_KEY")
  python scripts/collect_dart.py corpcodes
  python scripts/select_companies.py --marcap-csv data/external/marcap_20231228.csv
  python scripts/collect_dart.py all          # lists → major → docs (중단되면 같은 명령으로 이어받기)
  python scripts/collect_dart.py stats

같은 요청은 DATA/raw/dart_cache 에 저장돼 다시 보내지 않으므로, 끊기거나 일일 한도에 닿으면
같은 명령을 다시 실행하면 된다.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dartqa import collect  # noqa: E402
from dartqa.config import data_dir, get_api_key  # noqa: E402
from dartqa.dart_client import DailyLimitReached, DartClient  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["corpcodes", "lists", "major", "docs", "all", "stats"])
    ap.add_argument("--data-dir", default=None, help="데이터 루트 (기본: $DARTQA_DATA_DIR 또는 저장소/data)")
    ap.add_argument("--companies", default=None, help="기업 목록 CSV (기본: DATA/companies.csv)")
    ap.add_argument("--limit-companies", type=int, default=None, help="시험용: 앞의 N개사만")
    ap.add_argument("--pblntf-types", default="B,I", help="공시유형 (B=주요사항보고, I=거래소공시)")
    ap.add_argument("--window-months", type=int, default=12, help="list.json 조회 구간 길이(개월)")
    ap.add_argument("--other-ratio", type=float, default=1.0, help="원문을 받을 '기타' 공시 수 = 이벤트 수 × 비율")
    ap.add_argument("--min-interval", type=float, default=0.15, help="요청 간 최소 간격(초)")
    ap.add_argument("--daily-limit", type=int, default=19_000, help="이 스크립트가 하루에 쓸 최대 호출 수")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data = data_dir(a.data_dir)
    interim = data / "interim"
    paths = {
        "corp": interim / "corp_codes.csv",
        "disc": interim / "disclosures.csv",
        "major": interim / "major_reports.csv",
        "docs": interim / "doc_manifest.csv",
    }
    if a.step == "stats":
        return print_stats(paths)

    client = DartClient(get_api_key(), data / "raw" / "dart_cache", min_interval=a.min_interval, daily_limit=a.daily_limit)

    def companies() -> pd.DataFrame:
        p = Path(a.companies) if a.companies else data / "companies.csv"
        if not p.exists():
            raise SystemExit(f"{p} 가 없습니다. 먼저 scripts/select_companies.py 를 실행하세요.")
        df = pd.read_csv(p, dtype={"corp_code": str, "stock_code": str})
        return df.head(a.limit_companies) if a.limit_companies else df

    steps = ["lists", "major", "docs"] if a.step == "all" else [a.step]
    try:
        for step in steps:
            logging.info("=== %s 시작 (오늘 누적 호출 %d) ===", step, client.used_today())
            if step == "corpcodes":
                collect.fetch_corp_codes(client, paths["corp"])
            elif step == "lists":
                collect.fetch_disclosures(client, companies(), paths["disc"],
                                          pblntf_types=tuple(a.pblntf_types.split(",")), window_months=a.window_months)
            elif step == "major":
                collect.fetch_major_reports(client, companies(), paths["major"], window_months=a.window_months)
            elif step == "docs":
                disc = pd.read_csv(paths["disc"], dtype=str)
                if paths["docs"].exists():
                    manifest = pd.read_csv(paths["docs"], dtype=str)
                else:
                    manifest = collect.select_documents(disc, other_ratio=a.other_ratio)
                collect.fetch_documents(client, manifest, paths["docs"])
    except DailyLimitReached as e:
        logging.warning("일일 한도 도달: %s → 내일 같은 명령으로 이어서 실행하세요. (캐시 보존됨)", e)
        return 2
    finally:
        logging.info("이번 실행: 실제 호출 %d, 캐시 사용 %d, 오늘 누적 %d",
                     client.network_calls, client.cache_hits, client.used_today())
    return 0


def print_stats(paths) -> int:
    if paths["disc"].exists():
        d = pd.read_csv(paths["disc"], dtype=str)
        print(f"공시 {len(d):,}건, 기업 {d['corp_code'].nunique()}개")
        print(pd.crosstab(d["label"], d["split"].fillna("범위밖"), margins=True))
        print(pd.crosstab(d["label"], d["market"], margins=True))
        print("정정 공시:", (d["is_correction"] == "True").sum(), "/ 이후 정정된 원공시:", (d["later_corrected"] == "True").sum())
    if paths["major"].exists():
        m = pd.read_csv(paths["major"], dtype=str)
        if len(m):
            print(m.groupby("endpoint").size())
    if paths["docs"].exists():
        print(pd.read_csv(paths["docs"], dtype=str)["status"].fillna("미수집").value_counts())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
