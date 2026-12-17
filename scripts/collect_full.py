"""확대 수집 CLI: KOSPI·KOSDAQ 전체 상장사를 시가총액 순으로 (에이전트 검색 환경·데모용).

평가용 130개사(DATA/)는 건드리지 않고 결과는 FULL/ (기본: 저장소/data_full) 에 쓴다.
응답 캐시는 DATA/raw/dart_cache 를 같이 써서 이미 받은 기업은 다시 호출하지 않는다.
일일 한도에 닿으면 종료 코드 2로 끝나며, 다음 날 같은 명령을 다시 실행하면 이어서 받는다.

  python scripts/collect_full.py            # 이어받기 실행
  python scripts/collect_full.py --status   # 진행 상황만 출력
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dartqa import collect_full  # noqa: E402
from dartqa.config import REPO_ROOT, data_dir, get_api_key  # noqa: E402
from dartqa.dart_client import DailyLimitReached, DartClient  # noqa: E402
from select_companies import load_marcap  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="평가용 데이터 루트 (캐시·시총·고유번호를 읽음)")
    ap.add_argument("--full-dir", default=None, help="확대 수집 결과 폴더 (기본: 저장소/data_full)")
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--other-ratio", type=float, default=1.0)
    ap.add_argument("--max-companies", type=int, default=None)
    ap.add_argument("--daily-limit", type=int, default=19_000)
    ap.add_argument("--min-interval", type=float, default=0.15)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data = data_dir(a.data_dir)
    full = Path(a.full_dir) if a.full_dir else (data.parent / "data_full" if a.data_dir else REPO_ROOT / "data_full")
    full.mkdir(parents=True, exist_ok=True)

    # 평가용 고정본 확인용 사본 (최초 1회)
    snap = data / "eval130_snapshot"
    if not snap.exists():
        snap.mkdir(parents=True)
        for p in [data / "companies.csv", *sorted((data / "interim").glob("*.csv"))]:
            if p.exists():
                shutil.copy2(p, snap / p.name)

    uni_path = full / "companies_full.csv"
    if uni_path.exists():
        uni = pd.read_csv(uni_path, dtype={"corp_code": str, "stock_code": str})
    else:
        mc = load_marcap(data / "external" / "marcap_20231228.csv")
        corp = pd.read_csv(data / "interim" / "corp_codes.csv", dtype=str)
        uni, info = collect_full.build_universe(mc, corp)
        uni.to_csv(uni_path, index=False, encoding="utf-8-sig")
        (full / "universe_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
        print("대상 기업 구성:", info)

    cache = data / "raw" / "dart_cache"
    prog_path = full / "progress.json"
    prog = json.loads(prog_path.read_text()) if prog_path.exists() else {"done": 0}
    if a.status:
        client = DartClient("STATUS_ONLY", cache)
        print(f"완료 {prog['done']}/{len(uni)}개사, 오늘 호출 {client.used_today()}")
        return 0

    client = DartClient(get_api_key(), cache, min_interval=a.min_interval, daily_limit=a.daily_limit)
    try:
        prog = collect_full.run(client, uni, full, batch=a.batch, other_ratio=a.other_ratio, max_companies=a.max_companies)
        print(f"완료: {prog['done']}/{len(uni)}개사")
        return 0
    except DailyLimitReached as e:
        prog = json.loads(prog_path.read_text()) if prog_path.exists() else {"done": 0}
        logging.warning("일일 한도 도달: %s → 내일 같은 명령으로 이어서 실행하세요.", e)
        print(f"오늘 여기까지: 완료 {prog['done']}/{len(uni)}개사")
        return 2
    finally:
        logging.info("이번 실행: 실제 호출 %d, 캐시 사용 %d, 오늘 누적 %d",
                     client.network_calls, client.cache_hits, client.used_today())


if __name__ == "__main__":
    raise SystemExit(main())
