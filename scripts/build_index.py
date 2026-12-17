"""원문 → 텍스트·청크·Kiwi 토큰 캐시 → chunks.jsonl, BM25 확인, (선택) 임베딩 캐시.

  python scripts/build_index.py                 # 청크 만들기 (문서별 캐시로 이어서 실행)
  python scripts/build_index.py --rebuild       # 청크 설정을 바꾼 뒤 chunks.jsonl 다시 쓰기
  python scripts/build_index.py --embed         # B용 embeddinggemma 임베딩까지 (GPU 권장)
  python scripts/build_index.py --query "삼성전자 자기주식 취득 목적"   # 검색 확인
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dartqa.pipeline import Resources  # noqa: E402
from dartqa.preprocess import chunk_stats  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--rebuild", action="store_true", help="chunks.jsonl 다시 쓰기 (문서별 캐시는 설정이 같으면 재사용)")
    ap.add_argument("--embed", action="store_true", help="하이브리드(B)용 임베딩 계산·캐시")
    ap.add_argument("--query", default=None)
    ap.add_argument("--top-k", type=int, default=5)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    r = Resources(a.data_dir, rebuild_chunks=a.rebuild)
    print(f"청크 {len(r.chunks)}개, 문서 {len({c['rcept_no'] for c in r.chunks})}건")
    print(chunk_stats(r.chunks).to_string())
    retr = r.hybrid if a.embed else r.bm25
    if a.query:
        for h in retr.search(a.query, top_k=a.top_k):
            print(h.rank, round(h.score, 3), h.rcept_no, h.chunk.get("corp_name"), h.chunk.get("report_nm"),
                  "|", h.chunk["text"][:80].replace("\n", " / "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
