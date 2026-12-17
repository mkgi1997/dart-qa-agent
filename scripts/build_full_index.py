"""전체 상장사(data_full) 데모용 확대 색인 만들기. CPU 런타임으로 충분하다(GPU 한도를 쓰지 않는다).

  python scripts/build_full_index.py --full-dir DRIVE/data_full --cache-root DRIVE/data/raw/dart_cache --work /content/full_local

1) 원문 ZIP 을 Drive 에서 --work 로컬 디스크로 병렬 복사 (Drive 에서 한 건씩 읽으면 매우 느림)
2) 텍스트·청크·Kiwi 토큰 → WORK/index/full_index.sqlite (이어받기 가능)
3) BM25 가중치 행렬 → WORK/index/bm25_full.npz, bm25_vocab.json, full_index_info.json
4) 결과 4개 파일을 FULL/index/ 로 복사
평가용 130개사 데이터(data/)는 읽지도 바꾸지도 않는다(원문 캐시 폴더만 공유).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from dartqa.full_index import INFO_NAME, MATRIX_NAME, SQLITE_NAME, VOCAB_NAME, build_bm25, build_docs  # noqa: E402


def copy_zips(man: pd.DataFrame, src: Path, dst: Path, threads: int = 32) -> int:
    zips = man.loc[man["status"].astype(str) == "ok", "zip_path"].astype(str).tolist()

    def cp(rel):
        d = dst / rel
        if d.exists():
            return 0
        d.parent.mkdir(parents=True, exist_ok=True)
        tmp = d.with_suffix(".part")
        shutil.copyfile(src / rel, tmp)
        tmp.replace(d)
        return 1

    n, t0 = 0, time.time()
    with ThreadPoolExecutor(threads) as ex:
        for i, k in enumerate(ex.map(cp, zips), 1):
            n += k
            if i % 5000 == 0:
                logging.info("ZIP 복사 %d/%d (%.0f초)", i, len(zips), time.time() - t0)
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full-dir", required=True, help="확대 수집 폴더 (interim/disclosures.csv, doc_manifest.csv)")
    ap.add_argument("--cache-root", required=True, help="원문 ZIP 캐시 루트 (doc_manifest.zip_path 의 기준, 평가용과 공유)")
    ap.add_argument("--work", default=None, help="로컬 작업 폴더. 주면 ZIP 을 여기로 복사해 처리하고 결과를 FULL/index 로 복사")
    ap.add_argument("--workers", type=int, default=None, help="텍스트 추출 프로세스 수 (기본: CPU 수)")
    ap.add_argument("--limit", type=int, default=None, help="시험용: 앞 N건만")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    full, cache = Path(a.full_dir), Path(a.cache_root)
    work = Path(a.work) if a.work else full
    out = work / "index"
    t0 = time.time()
    if a.work:
        man = pd.read_csv(full / "interim" / "doc_manifest.csv", dtype=str)
        if a.limit:
            man = man[man["status"].astype(str) == "ok"].head(a.limit)
        n = copy_zips(man, cache, work / "raw" / "dart_cache")
        logging.info("ZIP 새로 복사 %d건 (%.0f초)", n, time.time() - t0)
        cache = work / "raw" / "dart_cache"
    r = build_docs(full, cache, out / SQLITE_NAME, workers=a.workers or os.cpu_count(), limit=a.limit)
    logging.info("문서 처리: %s", r)
    info = build_bm25(out / SQLITE_NAME, out)
    info["total_sec"] = round(time.time() - t0, 1)
    (out / INFO_NAME).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    logging.info("색인: %s", info)
    if a.work:
        dst = full / "index"
        dst.mkdir(parents=True, exist_ok=True)
        for f in (SQLITE_NAME, MATRIX_NAME, VOCAB_NAME, INFO_NAME):
            shutil.copyfile(out / f, dst / f)
        logging.info("Drive 로 복사 완료: %s", dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
