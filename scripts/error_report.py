"""오류 분석 표 만들기 (자동 분류 + 사람이 확정한 라벨 병합).

사용 예 (개발셋):
  python scripts/error_report.py --runs results/runs/dev_v3/*.jsonl --split dev \
      --labels docs/error_labels_dev.csv --tag dev_v3
평가셋 결과로 갱신할 때는 --runs 와 --split eval, --labels(새로 확정한 라벨 파일)만 바꾼다.

산출물 (--out, 기본 results/qa_eval/errors_<tag>/)
  error_cases.csv    오답 전부: 근거 신호 + auto_type(자동) + error_type/rationale/fix_idea(사람) + final_type
  error_types.csv    오류 유형 × 시스템 건수
  pair_C_C-1.csv     C와 C-1 문항별 정답 짝
  error_tables.md    리포트에 붙일 표 (유형×시스템, 시스템별 유형×질문유형, C vs C-1 짝, 확정 사례 목록)
라벨 파일 열: system, qid, error_type, rationale, fix_idea (error_type은 dartqa.error_analysis.ERROR_TYPES 키)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dartqa import error_analysis as ea  # noqa: E402
from dartqa import qa_score as qs  # noqa: E402
from dartqa.config import data_dir  # noqa: E402
from dartqa.qa_build import load_jsonl  # noqa: E402


def _cell(v) -> str:
    if isinstance(v, float):
        return "" if v != v else f"{v:.3g}"
    return str(v).replace("|", "/").replace("\n", " ")


def _md(df: pd.DataFrame, index=True) -> str:
    """tabulate 없이 마크다운 표."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(_cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=None, help="기본: DATA/qa/qa_all.jsonl")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="eval", choices=["eval", "dev", "all"])
    ap.add_argument("--disclosures", default=None, help="기본: DATA/interim/disclosures.csv (없으면 인용 분류 생략)")
    ap.add_argument("--labels", default=None, help="사람이 확정한 라벨 CSV")
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--out", default=None)
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args(argv)

    d = data_dir(a.data_dir)
    questions = load_jsonl(Path(a.questions) if a.questions else d / "qa" / "qa_all.jsonl")
    runs = qs.load_runs(a.runs)
    scored = qs.score_runs(questions, runs, split=None if a.split == "all" else a.split)
    disc = Path(a.disclosures) if a.disclosures else d / "interim" / "disclosures.csv"
    meta = ea.load_meta(disc) if disc.exists() else None
    labels = pd.read_csv(a.labels, dtype=str) if a.labels else None
    cases = ea.tag_errors(questions, runs, scored, meta, labels)

    out = Path(a.out) if a.out else ROOT / "results" / "qa_eval" / f"errors_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    enc = dict(index=False, encoding="utf-8-sig")
    cases.to_csv(out / "error_cases.csv", **enc)
    tt = ea.type_table(cases)
    tt.to_csv(out / "error_types.csv", encoding="utf-8-sig")
    systems = sorted(scored.system.unique())

    md = [f"# 오류 분석 표 ({a.tag}, 자동 생성)\n",
          f"문항 {scored.qid.nunique()}개 × 시스템 {', '.join(systems)}. 오답 = 근거 뒷받침 정답이 아닌 것.\n",
          "## 시스템별 요약\n", _md(qs.summarize(scored)[["system", "n", "grounded_acc", "grounded_ci95", "answer_acc",
                                                     "recall_at_5", "format_fail_rate", "tool_calls_mean"]].round(3), False),
          "\n## 오류 유형 × 시스템 (final_type: 사람 라벨 우선, 없으면 자동)\n", _md(tt),
          "\n자동 분류와 사람 라벨 일치: "
          + (f"{(cases.loc[cases.error_type != '', 'error_type'] == cases.loc[cases.error_type != '', 'auto_type']).mean():.0%}"
             f" ({(cases.error_type != '').sum()}건 중)" if (cases.error_type != "").any() else "사람 라벨 없음") + "\n"]
    for s in systems:
        md += [f"\n### {s}: 오류 유형 × 질문 유형\n", _md(ea.type_by_qtype(cases, s))]
    if {"C", "C-1"} <= set(systems):
        pt, j = ea.pair_table(scored)
        j.reset_index().to_csv(out / "pair_C_C-1.csv", **enc)
        md += ["\n## C vs C-1 문항별 짝 (근거 뒷받침 정답)\n", _md(pt),
               "\n" + str(qs.mcnemar(scored, "C", "C-1")) + "\n"]
        tcc = ea.tool_count_check(questions, runs, scored, "C")
        if len(tcc):
            tcc.to_csv(out / "tool_count_C.csv", **enc)
            md += ["\n## C: 분류 도구 건수 정확도 vs 최종 답 (개수·비교 문항 전체)\n",
                   "classify_event 기간 모드 결과에서 질문 이벤트 원공시를 기간별로 센 값이 정답과 같은지(도구)와 "
                   "최종 답 정오(근거 뒷받침)를 교차한다.\n", _md(ea.tool_count_summary(tcc))]
        c = cases[cases.system == "C"]
        if c["tool_count_ok"].notna().any():
            md += ["\n## C의 classify_event 건수 vs 정답 (개수·비교 오답)\n",
                   "도구 결과에서 질문 이벤트 원공시를 기간별로 센 값이 정답과 같으면, 틀린 원인은 모델(LLM) 쪽이다.\n",
                   _md(c[c.tool_count_ok.notna()][["qid", "qtype", "event", "gold", "answer", "tool_count", "tool_count_ok",
                                                   "final_type"]], False)]
    lab = cases[cases.rationale != ""]
    if len(lab):
        md += ["\n## 확정 사례\n", _md(lab[["system", "qid", "qtype", "event", "gold", "answer", "final_type", "rationale",
                                           "fix_idea"]], False)]
    (out / "error_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(tt.to_string())
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
