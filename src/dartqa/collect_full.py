"""확대 수집: KOSPI·KOSDAQ 전체 상장사 (에이전트 검색 환경·데모용).

평가용 130개사 데이터(DATA/)와 섞이지 않도록 결과는 별도 폴더(FULL/)에 쓴다.
API 응답 캐시는 평가용과 같은 폴더를 함께 써서, 이미 받은 130개사는 다시 호출하지 않는다.

- 대상: 2023-12-28 시가총액 파일의 KOSPI·KOSDAQ 종목 중 OpenDART 고유번호가 있는 기업.
  우선주는 고유번호가 보통주와 같아 자동으로 빠지고, 스팩·리츠 등은 EXCLUDE_NAME 으로 뺀다. KONEX 제외.
  2024년 이후 신규 상장사는 기준일 시가총액이 없어 포함하지 않는다(리포트 한계에 기록).
- 순서: 시가총액 큰 순. batch 개사씩 목록 → 주요사항 → 원문을 끝내고 다음 묶음으로 넘어가므로,
  일일 한도로 중간에 멈춰도 상위 기업부터 완결된 데이터가 남는다.
- 이어받기: progress.json 에 끝난 기업 수를 적고, 묶음별 결과를 이어 붙인다(앞 묶음 캐시를 다시 읽지 않음).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from . import collect
from .dart_client import DartClient

log = logging.getLogger(__name__)

EXCLUDE_NAME = ("스팩", "기업인수목적", "리츠", "REIT", "선박투자", "인프라투융자")
MARKETS = ("KOSPI", "KOSDAQ")


def build_universe(marcap: pd.DataFrame, corp: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """marcap: stock_code, corp_name_krx, market, marcap / corp: corp_code, corp_name, stock_code"""
    m = marcap.copy()
    m["market"] = m["market"].str.replace("KOSDAQ GLOBAL", "KOSDAQ")
    info = {"marcap_rows": len(m)}
    m = m[m["market"].isin(MARKETS)]
    info["kospi_kosdaq_rows"] = len(m)
    df = m.merge(corp[["corp_code", "corp_name", "stock_code"]], on="stock_code", how="inner")
    info["with_corp_code"] = len(df)
    excl = df["corp_name"].str.contains("|".join(EXCLUDE_NAME), regex=True)
    info["excluded_special"] = int(excl.sum())
    df = df[~excl].sort_values("marcap", ascending=False).drop_duplicates("corp_code")
    df = df.reset_index(drop=True)
    df["marcap_rank"] = df.index + 1
    info["universe"] = len(df)
    return df[["corp_code", "corp_name", "stock_code", "market", "marcap", "marcap_rank"]], info


def _append(path: Path, new: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    if path.exists():
        old = pd.read_csv(path, dtype=str)
        new = pd.concat([old, new.astype(str)], ignore_index=True)
    if len(new):
        new = new.drop_duplicates(key, keep="last")
    collect._write_csv(new, path)
    return new


def run(client: DartClient, universe: pd.DataFrame, out: Path, batch: int = 200,
        other_ratio: float = 1.0, max_companies: int | None = None) -> dict:
    """묶음 단위 수집. DailyLimitReached 는 진행 상황을 저장한 뒤 그대로 올린다."""
    out.mkdir(parents=True, exist_ok=True)
    prog_path = out / "progress.json"
    prog = json.loads(prog_path.read_text()) if prog_path.exists() else {"done": 0}
    total = len(universe) if max_companies is None else min(max_companies, len(universe))
    tmp = out / "_batch"
    while prog["done"] < total:
        lo, hi = prog["done"], min(prog["done"] + batch, total)
        comp = universe.iloc[lo:hi]
        log.info("=== 묶음 %d~%d / %d개사 (오늘 호출 %d) ===", lo + 1, hi, total, client.used_today())
        disc = collect.fetch_disclosures(client, comp, tmp / "disc.csv")
        major = collect.fetch_major_reports(client, comp, tmp / "major.csv")
        man_path = out / "interim" / "doc_manifest.csv"
        # 원문 대상: 이 묶음 기업만 새로 고른다(기존 묶음의 표본은 그대로 둔다)
        if prog.get("selected", 0) < hi:
            sel = collect.select_documents(disc, other_ratio=other_ratio) if len(disc) else pd.DataFrame()
            _append(out / "interim" / "disclosures.csv", disc, ["rcept_no"])
            if len(major):
                _append(out / "interim" / "major_reports.csv", major, ["endpoint", "rcept_no"])
            if len(sel):
                _append(man_path, sel, ["rcept_no"])
            prog["selected"] = hi
            prog_path.write_text(json.dumps(prog))
        if man_path.exists():
            manifest = pd.read_csv(man_path, dtype=str)
            pending = manifest["status"].fillna("").isin(["", "nan"]) if "status" in manifest else pd.Series(True, index=manifest.index)
            if pending.any():
                collect.fetch_documents(client, manifest, man_path)
        prog["done"] = hi
        prog_path.write_text(json.dumps(prog))
        universe.iloc[:hi].to_csv(out / "companies_done.csv", index=False, encoding="utf-8-sig")
    return prog
