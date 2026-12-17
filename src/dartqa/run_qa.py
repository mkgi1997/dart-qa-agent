"""문항 단위 실행·저장·이어서 실행.

결과 파일: <out_dir>/<시스템>.jsonl, 한 줄 = 한 문항. 이미 있는 qid 는 건너뛴다(Colab 세션이 끊겨도 같은 명령으로 이어감).
status == 'error' 인 줄은 retry_errors=True 일 때 다시 실행하고, 나중 줄이 앞 줄을 덮어쓴다(load_results 기준).

입력 문항 파일(JSONL 또는 CSV)에서 읽는 열은 id(또는 qid), question, answer_format 뿐이다. 정답 열은 시스템에 넘기지 않는다.
answer_format 이 있으면 질문 뒤에 "\n(답 형식: ...)" 를 붙여 모든 시스템에 똑같이 넘긴다(채점 파싱용).
"""
from __future__ import annotations

import json
import logging
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def load_questions(path: str | Path, split: str | None = None) -> list[dict]:
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        rows = pd.read_csv(path, dtype=str).to_dict("records")
    out = []
    for r in rows:
        if split and str(r.get("split")) != split:
            continue
        qid = str(r.get("qid") or r.get("id"))
        q = str(r["question"])
        fmt = r.get("answer_format")
        if isinstance(fmt, str) and fmt.strip():
            q += f"\n(답 형식: {fmt.strip()})"
        out.append({"qid": qid, "question": q})
    ids = [q["qid"] for q in out]
    assert len(ids) == len(set(ids)), "문항 id 중복"
    return out


def load_results(path: str | Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # 쓰는 중 끊긴 마지막 줄
                continue
            done[r["qid"]] = r
    return done


def run_questions(system, questions: list[dict], out_path: str | Path, retry_errors: bool = True,
                  limit: int | None = None, verbose: bool = True) -> list[dict]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_results(out_path)
    cfg = system.config()
    todo = [q for q in questions if q["qid"] not in done or (retry_errors and done[q["qid"]].get("status") == "error")]
    if limit is not None:
        todo = todo[:limit]
    n_done = sum(q["qid"] in done and done[q["qid"]].get("status") != "error" for q in questions)
    log.info("%s: 전체 %d, 완료 %d, 이번 실행 %d", system.name, len(questions), n_done, len(todo))
    with open(out_path, "a", encoding="utf-8") as f:
        for q in todo:
            t0 = time.time()
            try:
                res = system.answer(q["question"])
            except Exception as e:  # OOM 등: 기록하고 다음 문항으로
                res = {"answer": "", "evidence": [], "status": "error", "error": f"{type(e).__name__}: {e}",
                       "traceback": traceback.format_exc()[-2000:], "sec": round(time.time() - t0, 2)}
            rec = {"qid": q["qid"], "system": system.name, "question": q["question"], **res,
                   "config": cfg, "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[q["qid"]] = rec
            if verbose:
                print(f'{system.name} {q["qid"]:<8} {rec["status"]:<15} {rec.get("sec", 0):6.1f}s | {str(rec["answer"])[:60]!r}')
    return [done[q["qid"]] for q in questions if q["qid"] in done]


def summarize_runs(records: list[dict]) -> pd.DataFrame:
    """시스템별 실행 요약 (정답 채점은 평가 코드에서 한다). 형식 실패율은 LLM 호출 단위·문항 단위 둘 다."""
    rows = []
    for sysname, rs in pd.DataFrame(records).groupby("system"):
        calls = [f for r in rs["format_log"].dropna() for f in r] if "format_log" in rs else []
        n_calls = len(calls)
        strict_fail = sum(c["category"] != "ok" for c in calls)
        lenient_fail = sum(c["category"] not in ("ok", "ok_wrapped") for c in calls)
        row = {
            "system": sysname, "questions": len(rs),
            "answered": int(rs["status"].isin(["answered", "answered_forced"]).sum()),
            "format_fail_q": int((rs["status"] == "format_fail").sum()),
            "error_q": int((rs["status"] == "error").sum()),
            "llm_calls": n_calls,
            "json_fail_rate_strict": round(strict_fail / n_calls, 3) if n_calls else None,
            "json_fail_rate_lenient": round(lenient_fail / n_calls, 3) if n_calls else None,
            "evidence_unseen_q": int(rs["evidence_unseen"].map(lambda x: bool(x) if isinstance(x, list) else False).sum())
            if "evidence_unseen" in rs else 0,
            "avg_sec": round(float(rs["sec"].mean()), 2),
        }
        if "n_tool_calls" in rs:
            row["avg_tool_calls"] = round(float(rs["n_tool_calls"].fillna(0).mean()), 2)
        rows.append(row)
    return pd.DataFrame(rows)
