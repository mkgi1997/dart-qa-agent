"""QA 자동 채점 CLI.

사용 예:
  python scripts/score_qa.py --runs results/runs/A.jsonl results/runs/C.jsonl results/runs/C-1.jsonl
  python scripts/score_qa.py --runs results/runs/*.jsonl --split dev      # 개발셋으로 프롬프트 조정할 때

산출물 (--out, 기본 results/qa_eval/)
  scored.csv            문항×시스템 채점 결과
  summary.csv           시스템별 지표 (근거 뒷받침 정답률·95% CI, 숫자 정답률, Recall@5, 도구 호출, 지연)
  breakdown_*.csv       질문 유형/이벤트 유형/공시 길이/시장/정정 포함 분해 (표본 수, '표본 적음' 표시)
  mcnemar.csv           시스템 쌍별 짝 비교
  error_analysis.csv    오류 분석 양식 (자동 추정 유형 포함, error_type·rationale·fix_idea는 사람이 작성)
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dartqa import qa_score as qs  # noqa: E402
from dartqa.config import data_dir  # noqa: E402
from dartqa.qa_build import load_jsonl  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=None, help="기본: DATA/qa/qa_all.jsonl")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="eval", choices=["eval", "dev", "all"])
    ap.add_argument("--out", default=str(ROOT / "results" / "qa_eval"))
    ap.add_argument("--n-errors", type=int, default=20, help="오류 분석 양식 건수 (리포트 최소 15건)")
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args(argv)

    qpath = Path(a.questions) if a.questions else data_dir(a.data_dir) / "qa" / "qa_all.jsonl"
    questions = load_jsonl(qpath)
    runs = qs.load_runs(a.runs)
    scored = qs.score_runs(questions, runs, split=None if a.split == "all" else a.split)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    enc = dict(index=False, encoding="utf-8-sig")
    scored.to_csv(out / "scored.csv", **enc)
    summ = qs.summarize(scored)
    summ.to_csv(out / "summary.csv", **enc)
    for name, t in qs.all_breakdowns(scored).items():
        t.to_csv(out / f"breakdown_{qs.BREAKDOWNS[name]}.csv", encoding="utf-8-sig")
    systems = sorted(scored.system.unique())
    pd.DataFrame([qs.mcnemar(scored, x, y) for x, y in itertools.combinations(systems, 2)]).to_csv(out / "mcnemar.csv", **enc)
    qs.error_analysis_sheet(scored, n=a.n_errors).to_csv(out / "error_analysis.csv", **enc)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summ.round(3).to_string(index=False))
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
