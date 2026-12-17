"""QA 평가셋 생성 CLI. 수집 결과(disclosures.csv, major_reports.csv)에서 정답·근거를 자동 계산한다.

사용 예 (저장소 루트에서, 수집이 끝난 뒤):
  python scripts/build_qa.py                      # DATA/qa/ 에 qa_all·qa_dev·qa_eval.jsonl, 검수표, 보고서
  python scripts/build_qa.py --doc-length         # 근거 공시 원문 길이도 계산(공시 길이별 분해 평가용)
  python scripts/build_qa.py --fake               # 키 없이 가짜 데이터로 형식 확인 (DATA/qa_fake/)

산출물
  qa_all.jsonl / qa_dev.jsonl / qa_eval.jsonl   문항 200 (개발 40 / 평가 160) (정답, 근거 rcept_no, 인정 근거 묶음, 기간, 표시)
  qa_review.csv                                 수동 검수표 (DART 링크, 검수 우선순위, verdict·note 빈칸)
  qa_instances.csv                              이벤트 건 표 (원공시+정정 묶음, 금액, 고아·철회 표시)
  qa_build_report.json                          후보 수, 칸별 부족분과 대체 내역, 표시 건수
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dartqa import qa_build as qb  # noqa: E402
from dartqa.config import data_dir  # noqa: E402


def doc_lengths(data: Path) -> dict[str, int]:
    from dartqa.doc_text import zip_to_text
    man = pd.read_csv(data / "interim" / "doc_manifest.csv", dtype=str)
    cache = data / "raw" / "dart_cache"
    out = {}
    for r in man[man["status"] == "ok"].itertuples():
        try:
            out[str(r.rcept_no).zfill(14)] = len(zip_to_text(cache / r.zip_path))
        except Exception as e:  # 깨진 ZIP 등은 길이 없음으로 둔다
            print(f"[경고] {r.rcept_no}: {e}", file=sys.stderr)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--qa-begin", default="20250701", help="문항 근거 기간 시작 (기본: 분류기 학습 기간 이후)")
    ap.add_argument("--qa-end", default="20261130")
    ap.add_argument("--n-dev", type=int, default=qb.N_DEV)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-per-corp", type=int, default=6)
    ap.add_argument("--quarters", action="store_true", help="후보가 모자랄 때: 개수·합계·날짜 문항에 분기 단위 기간도 사용")
    ap.add_argument("--doc-length", action="store_true", help="원문 길이 계산 (docs 수집 후)")
    ap.add_argument("--fake", action="store_true", help="가짜 데이터로 실행 (실데이터 아님)")
    a = ap.parse_args(argv)

    data = data_dir(a.data_dir)
    if a.fake:
        sys.path.insert(0, str(ROOT / "tests"))
        from fake_qa import make_fake
        disc, major = make_fake(n_corps=100, seed=1)
        out = data / "qa_fake"
    else:
        disc = pd.read_csv(data / "interim" / "disclosures.csv", dtype={"rcept_no": str, "rcept_dt": str, "corp_code": str})
        mp = data / "interim" / "major_reports.csv"
        major = pd.read_csv(mp, dtype={"rcept_no": str}) if mp.exists() else None
        out = data / "qa"
    lens = doc_lengths(data) if a.doc_length and not a.fake else None

    qs, report = qb.build_qa(disc, major, a.qa_begin, a.qa_end, seed=a.seed, max_per_corp=a.max_per_corp,
                             doc_lengths=lens, quarters=a.quarters)
    qb.split_dev_eval(qs, a.n_dev, seed=a.seed)
    out.mkdir(parents=True, exist_ok=True)
    qb.save_jsonl(qs, out / "qa_all.jsonl")
    qb.save_jsonl([q for q in qs if q.split == "dev"], out / "qa_dev.jsonl")
    qb.save_jsonl([q for q in qs if q.split == "eval"], out / "qa_eval.jsonl")
    qb.review_sheet(qs).to_csv(out / "qa_review.csv", index=False, encoding="utf-8-sig")
    qb.instances_frame(qb.build_event_instances(disc, major)).to_csv(out / "qa_instances.csv", index=False, encoding="utf-8-sig")
    (out / "qa_build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "candidates"}, ensure_ascii=False, indent=2))
    if report["shortfall"] or report.get("unfilled"):
        print("[주의] 칸별 부족분이 있습니다. shortfall은 같은 유형의 다른 이벤트로 채웠고(refill), unfilled는 못 채운 수입니다.\n"
              "       대응 순서: --quarters → --max-per-corp 8 → 이벤트 활발 기업 추가 수집 → --qa-begin 앞당김(리포트에 명시)")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
