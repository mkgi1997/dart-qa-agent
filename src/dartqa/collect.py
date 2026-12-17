"""수집 단계 함수들. CLI는 scripts/collect_dart.py.

데이터 배치 (DATA = config.data_dir()):
  DATA/raw/dart_cache/        API 원응답 캐시 (이어받기의 기준, 지우지 않으면 재요청 없음)
  DATA/interim/corp_codes.csv 상장사 고유번호
  DATA/companies.csv          수집 대상 기업 목록 (select_companies.py 산출, 저장소에 커밋)
  DATA/interim/disclosures.csv 공시 목록 + 약지도 라벨 + 정정 표시 + 분할
  DATA/interim/major_reports.csv 주요사항보고서 주요정보 + 금액
  DATA/interim/doc_manifest.csv 원문 다운로드 대상과 상태
"""
from __future__ import annotations

import io
import logging
import random
import xml.etree.ElementTree as ET
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd

from .config import COLLECT_BEGIN, COLLECT_END, split_of
from .dart_client import DartClient
from .labels import OTHER, parse_title
from .major_reports import ENDPOINTS, amount_of

log = logging.getLogger(__name__)
PAGE_COUNT = 100  # list.json 최대값


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def date_windows(begin: str, end: str, months: int) -> list[tuple[str, str]]:
    """[begin, end]를 months 개월 단위 구간으로 나눈다. (YYYYMMDD 문자열)"""
    b = date(int(begin[:4]), int(begin[4:6]), int(begin[6:]))
    e = date(int(end[:4]), int(end[4:6]), int(end[6:]))
    out = []
    cur = b
    while cur <= e:
        m = cur.month - 1 + months
        nxt = date(cur.year + m // 12, m % 12 + 1, 1)
        last = min(e, date.fromordinal(nxt.toordinal() - 1))
        out.append((cur.strftime("%Y%m%d"), last.strftime("%Y%m%d")))
        cur = nxt
    return out


# ---------------------------------------------------------------- 1. 고유번호
def fetch_corp_codes(client: DartClient, out_path: Path) -> pd.DataFrame:
    zpath = client.get_zip("corpCode.xml", {})
    with zipfile.ZipFile(zpath) as z:
        xml = z.read(z.namelist()[0])
    root = ET.parse(io.BytesIO(xml)).getroot()
    rows = []
    for el in root.iter("list"):
        rec = {c.tag: (c.text or "").strip() for c in el}
        if rec.get("stock_code"):
            rows.append(rec)
    df = pd.DataFrame(rows)
    _write_csv(df, out_path)
    log.info("상장사 고유번호 %d건", len(df))
    return df


# ---------------------------------------------------------------- 2. 공시 목록
def iter_list_pages(client: DartClient, params: dict) -> list[dict]:
    """list.json 전체 페이지를 모아 반환."""
    items, page = [], 1
    while True:
        data = client.get_json("list.json", {**params, "page_no": page, "page_count": PAGE_COUNT})
        if data.get("status") == "013":
            break
        items.extend(data.get("list", []))
        if page >= int(data.get("total_page", 1)):
            break
        page += 1
    return items


def enrich_disclosures(items: list[dict]) -> pd.DataFrame:
    if not items:
        return pd.DataFrame()
    df = pd.DataFrame(items).drop_duplicates("rcept_no")
    info = pd.DataFrame([parse_title(r, m).to_dict() for r, m in zip(df["report_nm"], df["rm"].fillna(""))])
    df = pd.concat([df.reset_index(drop=True), info], axis=1)
    df["split"] = df["rcept_dt"].map(split_of)
    df["market"] = df["corp_cls"].map({"Y": "KOSPI", "K": "KOSDAQ"}).fillna("기타")
    return df.sort_values(["corp_code", "rcept_dt", "rcept_no"]).reset_index(drop=True)


def fetch_disclosures(
    client: DartClient,
    companies: pd.DataFrame,
    out_path: Path,
    pblntf_types=("B", "I"),
    begin: str = COLLECT_BEGIN,
    end: str = COLLECT_END,
    window_months: int = 12,
) -> pd.DataFrame:
    items = []
    windows = date_windows(begin, end, window_months)
    for i, corp in enumerate(companies["corp_code"].astype(str).str.zfill(8), 1):
        for ty in pblntf_types:
            for b, e in windows:
                got = iter_list_pages(client, {"corp_code": corp, "bgn_de": b, "end_de": e, "pblntf_ty": ty})
                for it in got:
                    it["pblntf_ty"] = ty
                items.extend(got)
        if i % 10 == 0:
            log.info("목록 %d/%d개사 완료 (누적 %d건, 오늘 호출 %d)", i, len(companies), len(items), client.used_today())
    df = enrich_disclosures(items)
    _write_csv(df, out_path)
    return df


# ---------------------------------------------------------------- 3. 주요사항보고서 주요정보
def fetch_major_reports(
    client: DartClient,
    companies: pd.DataFrame,
    out_path: Path,
    begin: str = COLLECT_BEGIN,
    end: str = COLLECT_END,
    window_months: int = 12,
) -> pd.DataFrame:
    rows = []
    for corp in companies["corp_code"].astype(str).str.zfill(8):
        for ep, spec in ENDPOINTS.items():
            for b, e in date_windows(begin, end, window_months):
                data = client.get_json(ep, {"corp_code": corp, "bgn_de": b, "end_de": e})
                for r in data.get("list", []):
                    r = dict(r)
                    r["endpoint"] = ep
                    r["event"] = spec["event"]
                    r["amount_krw"] = amount_of(r, ep)
                    rows.append(r)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(["endpoint", "rcept_no"]).sort_values(["corp_code", "rcept_no"])
    _write_csv(df, out_path)
    log.info("주요사항 구조화 데이터 %d건", len(df))
    return df


# ---------------------------------------------------------------- 4. 원문
def select_documents(disc: pd.DataFrame, other_ratio: float = 1.0, seed: int = 42) -> pd.DataFrame:
    """이벤트 공시는 전부, 기타는 분할별로 이벤트 수 × other_ratio 만큼 무작위 표본.

    분류기의 '기타' 클래스와 hard negative(자기주식처분결정, 공급계약해지 등)를 확보하기 위함.
    이벤트 공시를 먼저 받도록 정렬해, 중간에 한도로 멈춰도 핵심 데이터가 먼저 쌓이게 한다.
    """
    ev = disc[disc["label"] != OTHER]
    picks = [ev.assign(doc_priority=0)]
    rng = random.Random(seed)
    for split, g in disc[disc["label"] == OTHER].groupby("split", dropna=False):
        n_ev = int((ev["split"] == split).sum()) if pd.notna(split) else 0
        k = min(len(g), max(int(round(n_ev * other_ratio)), 0))
        idx = rng.sample(list(g.index), k) if k else []
        picks.append(g.loc[sorted(idx)].assign(doc_priority=1))
    sel = pd.concat(picks).sort_values(["doc_priority", "rcept_dt", "rcept_no"])
    return sel[["rcept_no", "corp_code", "corp_name", "rcept_dt", "label", "split", "doc_priority"]].reset_index(drop=True)


def fetch_documents(client: DartClient, manifest: pd.DataFrame, out_path: Path, save_every: int = 50) -> pd.DataFrame:
    manifest = manifest.copy()
    if "status" not in manifest:
        manifest["status"] = ""
    if "zip_path" not in manifest:
        manifest["zip_path"] = ""
    manifest["status"] = manifest["status"].fillna("").astype(str)
    manifest["zip_path"] = manifest["zip_path"].fillna("").astype(str)
    try:
        for n, i in enumerate(manifest.index, 1):
            if manifest.at[i, "status"] in ("ok", "missing"):
                continue
            path = client.get_zip("document.xml", {"rcept_no": str(manifest.at[i, "rcept_no"])})
            manifest.at[i, "status"] = "ok" if path else "missing"
            manifest.at[i, "zip_path"] = str(path.relative_to(client.cache_dir)) if path else ""
            if n % save_every == 0:
                _write_csv(manifest, out_path)
                log.info("원문 %d/%d (오늘 호출 %d)", n, len(manifest), client.used_today())
    finally:  # 한도 초과·중단 시에도 진행 상황 저장
        _write_csv(manifest, out_path)
    return manifest
