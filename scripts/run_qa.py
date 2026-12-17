"""질의응답 시스템 실행 (문항 단위 저장, 끊기면 같은 명령으로 이어서 실행).

  python scripts/run_qa.py --systems A,C,C-1 --questions data/qa/qa_dev.jsonl --out-dir results/qa/dev
  python scripts/run_qa.py --systems B --questions ... --limit 5      # 시험 삼아 5문항만

생성 모델은 google/gemma-4-E4B-it 4bit (GPU 필요). 예비 모델은 환경변수 DARTQA_MODEL_ID 로 바꾼다.
결과: <out-dir>/<시스템>.jsonl + <out-dir>/run_summary.csv
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dartqa.pipeline import Resources  # noqa: E402
from dartqa.run_qa import load_questions, run_questions, summarize_runs  # noqa: E402
from dartqa.systems import SYSTEM_NAMES  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", default="A,C,C-1")
    ap.add_argument("--questions", required=True, help="문항 파일 (JSONL/CSV, 열: id 또는 qid, question)")
    ap.add_argument("--split", default=None, help="문항 파일에 split 열이 있으면 dev/test 등으로 거르기")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--event-source", default="none", choices=["title", "classifier", "none"])
    ap.add_argument("--classifier-dir", default=os.environ.get("DARTQA_CLASSIFIER_DIR"),
                    help="classify_event 가 쓸 분류기 폴더 (예: DATA/models/classifier/klue_roberta). 없으면 제목 규칙(임시)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    names = [s.strip() for s in a.systems.split(",") if s.strip()]
    bad = set(names) - set(SYSTEM_NAMES)
    if bad:
        raise SystemExit(f"알 수 없는 시스템: {bad}")
    from dartqa.llm import HFChatLLM
    llm = HFChatLLM()
    clf = None
    if a.classifier_dir:
        from dartqa.classifier import load_classifier
        clf = load_classifier(a.classifier_dir)
        logging.info("classify_event 분류기: %s (%s)", clf.name, a.classifier_dir)
    else:
        logging.warning("분류기 폴더가 없어 제목 규칙 분류기를 씁니다. 최종 C vs C-1 비교에는 --classifier-dir 를 주세요.")
    res = Resources(a.data_dir, classifier=clf, event_source=None if a.event_source == "none" else a.event_source)
    qs = load_questions(a.questions, a.split)
    out = Path(a.out_dir)
    records = []
    for name in names:
        records += run_questions(res.system(name, llm), qs, out / f"{name}.jsonl", limit=a.limit)
    summary = summarize_runs(records)
    summary.to_csv(out / "run_summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
