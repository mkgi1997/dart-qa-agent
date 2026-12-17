"""QA 평가셋 자동 생성: 수집된 구조화 데이터(공시 목록 + 주요사항보고서 금액)에서 정답과 근거를 계산한다.

입력
- disclosures.csv (collect.enrich_disclosures 산출: label, is_correction, later_corrected, is_withdrawn,
  later_withdrawn, is_subsidiary, base_title, market, split ...)
- major_reports.csv (collect.fetch_major_reports 산출: rcept_no, endpoint, event, amount_krw)

단계
1. build_event_instances: 공시(제출 건) → '이벤트 건'(원공시 + 그 정정공시 묶음)
2. 후보 생성: (회사, 이벤트, 기간) 조합마다 4개 유형 문항 후보와 정답 계산
3. 배분표(ALLOCATION)대로 층화 추출, 시장(KOSPI/KOSDAQ) 교대·회사당 문항 수 상한
4. split_dev_eval: (유형→이벤트) 2단계 층화로 개발 40 / 평가 160

정정·철회·자회사 처리 규칙 (리포트 '데이터' 절에 그대로 옮긴다)
R1. 세는 단위는 '이벤트 건'이다. [기재정정]·[첨부정정] 등 정정 공시는 새 건으로 세지 않고 원공시 건에 묶는다.
R2. 정정 공시는 같은 회사·같은 라벨에서, 정정 접수일 이전의 가장 가까운 원공시에 묶는다.
    비고(rm)에 '정'이 있는 원공시를 우선하고, 후보가 180일 안에 둘 이상이면 link_low_conf로 표시(수동 검수 대상).
R3. 이벤트 건의 날짜는 원공시 접수일이다. 원공시가 수집 기간 밖이라 못 찾은 정정 공시(고아)는 집계하지 않고,
    그 정정 공시가 기간 안에 있는 (회사, 이벤트, 기간) 조합으로는 문항을 만들지 않는다(애매함 제거).
R4. 금액은 묶음 안에서 DS005 금액이 있는 가장 마지막 제출 건(최종 정정)의 값을 쓴다. 원공시와 다르면 amount_changed.
R5. 철회([철회] 공시 또는 rm '철')된 건, 자회사의 주요경영사항은 집계에서 빼며,
    그런 건이 기간 안에 있는 (회사, 이벤트, 기간) 조합으로는 문항을 만들지 않는다.
R6. 근거로 인정하는 접수번호는 묶음의 모든 제출 건(원공시·정정 어느 것을 인용해도 정답).
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from .labels import EVENTS, OTHER, normalize_title

QTYPES = ["lookup", "count", "sum", "compare"]
QTYPE_KO = {"lookup": "단순 조회", "count": "개수 집계", "sum": "금액 합계", "compare": "기간 비교"}
AMOUNT_EVENTS = ["유상증자결정", "전환사채권발행결정", "자기주식취득결정"]  # DS005 금액이 있는 이벤트

EVENT_KO = {
    "유상증자결정": "유상증자 결정",
    "전환사채권발행결정": "전환사채(CB) 발행 결정",
    "자기주식취득결정": "자기주식 취득 결정",
    "단일판매·공급계약체결": "단일판매·공급계약 체결",
    "최대주주변경": "최대주주 변경",
}
AMOUNT_KO = {
    "유상증자결정": "조달 금액(자금조달 목적별 금액 합계)",
    "전환사채권발행결정": "사채 권면총액",
    "자기주식취득결정": "취득 예정 금액(보통주식·기타주식 포함)",  # 12/3: 보통주만 답하는 모호함 제거
}
# 단순 조회(금액) 문항에서만 쓰는 표현: 한 공시 안 항목 합계임을 분명히 한다
AMOUNT_KO_LOOKUP = {"자기주식취득결정": "취득 예정 금액 합계(보통주식·기타주식)"}

# 유형 × 이벤트 배분 (합 200 = 개발 40 + 평가 160). 금액 합계는 DS005 금액이 있는 3개 이벤트만.
# 100문항에서 늘린 이유: 평가 80문항이면 유형·이벤트별 칸이 10건 안팎이라 분해 평가와 McNemar 검정력이 약함.
ALLOCATION: dict[str, dict[str, int]] = {
    "lookup": {e: 10 for e in EVENTS},
    "count": {e: 12 for e in EVENTS},
    "sum": {"유상증자결정": 14, "전환사채권발행결정": 14, "자기주식취득결정": 12},
    "compare": {e: 10 for e in EVENTS},
}
N_DEV = 40

# 모든 시스템 프롬프트에 똑같이 넣는 공통 답변 규칙 (시스템 간 공정성)
COMMON_INSTRUCTIONS = (
    "답변 규칙: 1) final_answer는 문항의 '답 형식'대로 핵심 값을 맨 앞에 쓴다. "
    "2) evidence에는 답의 근거가 된 공시의 접수번호(14자리)를 모두 넣는다. "
    "3) 정정 공시는 새 공시로 세지 않고 원래 공시와 같은 건으로 보며, 금액은 최종 정정 기준이다. "
    "4) 철회된 공시와 자회사의 주요경영사항은 세지 않는다. "
    "5) 금액이 여러 항목(예: 보통주식·기타주식, 목적별 금액)으로 나뉘면 합계를 맨 앞에 쓰고 괄호 안에 항목별 금액을 적는다 "
    "(예: 30,000,000,000원 (보통주식 20,000,000,000원, 기타주식 10,000,000,000원)). "
    "6) 질문이 두 가지 이상으로 읽히면 가장 그럴듯한 해석의 답을 맨 앞에 쓰고, 괄호 안에 다른 해석과 그 답을 적는다."
)

ANSWER_FORMAT = {
    "count": "'N건' (예: 2건, 없으면 0건)",
    "sum": "'합계 금액 원' (예: 125,000,000,000원)",
    "lookup_amount": "'금액 원' (예: 30,000,000,000원)",
    "lookup_date": "'YYYY-MM-DD'",
    "compare": "'<더 많은 기간 또는 같음> (<기간1> N건, <기간2> M건)'",
}


# ====================================================================== 기간
@dataclass(frozen=True)
class Period:
    key: str          # 2025H2, 2026Q1, 2026Y ...
    label: str        # 질문에 쓰는 이름: '2025년 하반기(7~12월)'
    begin: str        # YYYYMMDD
    end: str
    kind: str         # year/half/quarter
    full: bool        # 기간 전체가 수집 범위 안인가
    aliases: tuple = ()


def _ymd(s: str) -> date:
    return datetime.strptime(s, "%Y%m%d").date()


def _month_end(y: int, m: int) -> date:
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return date(ny, nm, 1) - timedelta(days=1)


def make_periods(begin: str, end: str) -> list[Period]:
    """[begin, end] 안의 연·반기·분기. 일부만 걸친 기간은 '2026년 7~11월'처럼 월을 명시한다."""
    b, e = _ymd(begin), _ymd(end)
    out = []
    for y in range(b.year, e.year + 1):
        for kind, spans in (
            ("year", [(1, 12, "", f"{y}Y")]),
            ("half", [(1, 6, "상반기", f"{y}H1"), (7, 12, "하반기", f"{y}H2")]),
            ("quarter", [(3 * q - 2, 3 * q, f"{q}분기", f"{y}Q{q}") for q in range(1, 5)]),
        ):
            for m1, m2, name, key in spans:
                pb, pe = date(y, m1, 1), _month_end(y, m2)
                cb, ce = max(pb, b), min(pe, e)
                if cb > ce:
                    continue
                full = cb == pb and ce == pe
                mm1, mm2 = cb.month, ce.month
                if full and kind == "year":
                    label, aliases = f"{y}년", [f"{y}년", f"{y}년도"]
                elif full and kind == "half":
                    label = f"{y}년 {name}({m1}~{m2}월)"
                    aliases = [label, f"{y}년 {name}", f"{str(y)[2:]}년 {name}", f"{y} {name}", f"{y}년 {m1}~{m2}월"]
                elif full:
                    label = f"{y}년 {name}"
                    aliases = [label, f"{str(y)[2:]}년 {name}", f"{y} {name}", f"{y}년 {m1}~{m2}월"]
                else:
                    label = f"{y}년 {mm1}~{mm2}월" if mm1 != mm2 else f"{y}년 {mm1}월"
                    aliases = [label, f"{y}년 {mm1}월~{mm2}월", f"{y}년 {mm1}-{mm2}월"] + ([f"{y}년"] if kind == "year" else [])
                out.append(Period(key, label, cb.strftime("%Y%m%d"), ce.strftime("%Y%m%d"), kind, full,
                                  tuple(dict.fromkeys(aliases))))
    # 같은 범위가 겹치면(예: 2025년 7~12월(연, 일부) = 2025년 하반기(완전)) 완전한 기간을 남긴다
    seen, uniq = set(), []
    for p in sorted(out, key=lambda p: not p.full):
        if (p.begin, p.end) in seen:
            continue
        seen.add((p.begin, p.end))
        uniq.append(p)
    return sorted(uniq, key=lambda p: (p.begin, ["year", "half", "quarter"].index(p.kind)))


def compare_pairs(periods: list[Period]) -> list[tuple[Period, Period]]:
    """같은 단위의 연속된 두 기간(둘 다 완전한 기간)."""
    pairs = []
    for kind in ("year", "half", "quarter"):
        ps = sorted([p for p in periods if p.kind == kind and p.full], key=lambda p: p.begin)
        pairs += list(zip(ps, ps[1:]))
    return pairs


# ====================================================================== 이벤트 건
@dataclass
class Instance:
    instance_id: str
    corp_code: str
    corp_name: str
    market: str
    event: str
    date: str | None              # 원공시 접수일 YYYYMMDD (고아면 None)
    members: list[str]            # 묶음 접수번호 (제출 순)
    member_dates: list[str]
    canonical: str | None         # 원공시 접수번호
    n_corrections: int = 0
    withdrawn: bool = False
    subsidiary: bool = False
    orphan: bool = False
    link_low_conf: bool = False
    amount_krw: int | None = None
    amount_original: int | None = None
    amount_changed: bool = False


def _b(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "y")
    return bool(v) if pd.notna(v) else False


def build_event_instances(disc: pd.DataFrame, major: pd.DataFrame | None = None) -> list[Instance]:
    d = disc[disc["label"].isin(EVENTS)].copy()
    d["rcept_no"] = d["rcept_no"].astype(str).str.zfill(14)
    d["rcept_dt"] = d["rcept_dt"].astype(str)
    for c in ("is_correction", "later_corrected", "is_withdrawn", "later_withdrawn", "is_subsidiary"):
        d[c] = d[c].map(_b) if c in d else False
    if "base_title" not in d:
        d["base_title"] = d["report_nm"]
    d["norm_title"] = d["base_title"].map(normalize_title)
    if "market" not in d:
        d["market"] = d.get("corp_cls", pd.Series("", index=d.index)).map({"Y": "KOSPI", "K": "KOSDAQ"}).fillna("기타")

    amounts: dict[str, int] = {}
    if major is not None and not major.empty:
        m = major.dropna(subset=["amount_krw"]).copy()
        m["rcept_no"] = m["rcept_no"].astype(str).str.zfill(14)
        amounts = {r: int(a) for r, a in zip(m["rcept_no"], m["amount_krw"])}

    out: list[Instance] = []
    for (corp, label), g in d.sort_values(["rcept_dt", "rcept_no"]).groupby(["corp_code", "label"], sort=False):
        groups: list[Instance] = []
        for _, r in g.iterrows():
            if not r["is_correction"] and not r["is_withdrawn"]:
                groups.append(Instance(
                    instance_id=f"{corp}-{r['rcept_no']}", corp_code=str(corp), corp_name=r["corp_name"],
                    market=r["market"], event=label, date=r["rcept_dt"], members=[r["rcept_no"]],
                    member_dates=[r["rcept_dt"]], canonical=r["rcept_no"],
                    withdrawn=r["later_withdrawn"], subsidiary=r["is_subsidiary"],
                ))
                groups[-1]._flagged = r["later_corrected"] or r["later_withdrawn"]  # type: ignore[attr-defined]
                groups[-1]._title = r["norm_title"]  # type: ignore[attr-defined]
                continue
            # 정정·철회 공시 → 원공시 찾기 (R2)
            prev = [x for x in groups if not x.orphan and x.date <= r["rcept_dt"]]
            flagged = [x for x in prev if getattr(x, "_flagged", False)]
            pool = flagged or prev
            same_title = [x for x in pool if getattr(x, "_title", "") == r["norm_title"]]
            pool = same_title or pool
            if not pool:
                groups.append(Instance(
                    instance_id=f"{corp}-orphan-{r['rcept_no']}", corp_code=str(corp), corp_name=r["corp_name"],
                    market=r["market"], event=label, date=None, members=[r["rcept_no"]],
                    member_dates=[r["rcept_dt"]], canonical=None, orphan=True,
                    withdrawn=r["is_withdrawn"], subsidiary=r["is_subsidiary"],
                ))
                continue
            tgt = pool[-1]
            near = [x for x in pool if (_ymd(r["rcept_dt"]) - _ymd(x.date)).days <= 180]
            if len(near) > 1:
                tgt.link_low_conf = True
            tgt.members.append(r["rcept_no"])
            tgt.member_dates.append(r["rcept_dt"])
            if r["is_correction"]:
                tgt.n_corrections += 1
            if r["is_withdrawn"]:
                tgt.withdrawn = True
        for x in groups:  # 금액 (R4)
            vals = [amounts[m] for m in x.members if m in amounts]
            if vals:
                x.amount_krw = vals[-1]
                x.amount_original = vals[0]
                x.amount_changed = len(set(vals)) > 1
            for attr in ("_flagged", "_title"):
                x.__dict__.pop(attr, None)
        out += groups
    return out


def instances_frame(instances: list[Instance]) -> pd.DataFrame:
    return pd.DataFrame([asdict(x) for x in instances])


# ====================================================================== 후보와 정답
@dataclass
class Question:
    qid: str
    qtype: str                    # lookup/count/sum/compare
    subtype: str                  # lookup_date/lookup_amount/count/sum/compare
    event: str
    corp_code: str
    corp_name: str
    market: str
    question: str
    answer_format: str
    answer: dict                  # {"value":..., "text":...} / compare: {"choice","count_a","count_b"}
    gold_evidence: list[str]      # 이벤트 건별 원공시(대표) 접수번호
    gold_evidence_groups: list[list[str]]  # 건별 인정 접수번호 묶음 (R6)
    periods: list[dict]
    flags: dict = field(default_factory=dict)  # has_correction, amount_changed, link_low_conf, zero_answer
    doc_len_chars: float | None = None
    split: str | None = None      # dev/eval

    def to_dict(self) -> dict:
        return asdict(self)


def _fmt_won(n: int) -> str:
    return f"{n:,}원"


def _fmt_date(s: str) -> str:
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def _fmt_date_ko(s: str) -> str:
    return f"{int(s[:4])}년 {int(s[4:6])}월 {int(s[6:])}일"


_DIGIT_JONG = {"0": True, "1": True, "2": False, "3": True, "4": False, "5": False, "6": True, "7": True, "8": True, "9": False}


def _has_jong(word: str) -> bool:
    w = re.sub(r"\([^)]*\)\s*$", "", word).strip() or word
    ch = w[-1]
    if "가" <= ch <= "힣":
        return (ord(ch) - 0xAC00) % 28 != 0
    if ch.isdigit():
        return _DIGIT_JONG[ch]
    return ch.upper() in "LMNR"  # 영문 약칭: 엘·엠·엔·알 정도만 받침으로 본다


def _rieul_jong(word: str) -> bool:
    w = re.sub(r"\([^)]*\)\s*$", "", word).strip() or word
    ch = w[-1]
    return "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 == 8


def josa(word: str, pair: str) -> str:
    """josa('카카오', '이/가') → '카카오가'. '으로/로'는 ㄹ받침이면 '로'."""
    with_j, without = pair.split("/")
    if pair == "으로/로":
        return word + ("으로" if _has_jong(word) and not _rieul_jong(word) else "로")
    return word + (with_j if _has_jong(word) else without)


TEMPLATES = {
    "count": [
        "{corp_ga} {period}에 {ev} 공시를 몇 번 했어?",
        "{period} 동안 {corp}의 {ev} 공시는 몇 건이야?",
        "{corp_neun} {period}에 {ev_eul} 몇 차례 공시했나요?",
    ],
    "sum": [
        "{corp_ga} {period}에 공시한 {ev}의 {amt_eul} 모두 더하면 얼마야?",
        "{period} {corp}의 {ev} 공시 {amt} 합계는?",
        "{corp}의 {period} {ev} 공시들에서 {amt}의 총합을 알려줘.",
    ],
    "lookup_date": [
        "{corp_ga} {period}에 처음으로 {ev} 공시를 낸 날짜는?",
        "{period} 중 {corp}의 첫 번째 {ev} 공시는 언제였어?",
    ],
    "lookup_amount": [
        "{corp_ga} {date}에 공시한 {ev}의 {amt_eun} 얼마야?",
        "{date} {corp} {ev} 공시에 나온 {amt_eul} 알려줘.",
    ],
    "compare": [
        "{corp_neun} {pa_wa} {pb} 중 언제 {ev} 공시가 더 많았어?",
        "{corp}의 {ev} 공시 건수를 {pa_wa} {pb_ro} 비교하면 어느 쪽이 더 많아?",
    ],
}


def _fill(corp="", ev="", amt="", **kw) -> dict:
    d = dict(corp=corp, ev=ev, amt=amt, **kw)
    d.update(corp_ga=josa(corp, "이/가"), corp_neun=josa(corp, "은/는"), ev_eul=josa(ev, "을/를"),
             amt_eul=josa(amt, "을/를") if amt else "", amt_eun=josa(amt, "은/는") if amt else "")
    if "pa" in kw:
        d.update(pa_wa=josa(kw["pa"], "과/와"), pb_ro=josa(kw["pb"], "으로/로"))
    return d


def _p_dict(p: Period) -> dict:
    return {"key": p.key, "label": p.label, "begin": p.begin, "end": p.end, "aliases": list(p.aliases)}


class _Index:
    """회사·이벤트별 이벤트 건 조회와 '애매한 조합' 판정."""

    def __init__(self, instances: list[Instance]):
        self.by = defaultdict(list)
        for x in instances:
            self.by[(x.corp_code, x.event)].append(x)
        self.corps = {x.corp_code: (x.corp_name, x.market) for x in instances}

    def countable(self, corp, ev, p: Period) -> list[Instance]:
        return sorted(
            [x for x in self.by[(corp, ev)] if not x.orphan and not x.withdrawn and not x.subsidiary
             and p.begin <= x.date <= p.end],
            key=lambda x: (x.date, x.canonical),
        )

    def ambiguous(self, corp, ev, p: Period) -> bool:
        """R3·R5: 기간 안에 고아 정정·철회·자회사 공시가 걸리면 애매한 조합."""
        for x in self.by[(corp, ev)]:
            in_p = any(p.begin <= d <= p.end for d in x.member_dates) or (x.date and p.begin <= x.date <= p.end)
            if in_p and (x.orphan or x.withdrawn or x.subsidiary):
                return True
        return False

    def has_event(self, corp, ev) -> bool:
        return any(not x.orphan for x in self.by[(corp, ev)])


def _flags(xs: list[Instance]) -> dict:
    return {
        "has_correction": any(x.n_corrections for x in xs),
        "amount_changed": any(x.amount_changed for x in xs),
        "link_low_conf": any(x.link_low_conf for x in xs),
        "zero_answer": not xs,
    }


def generate_candidates(instances: list[Instance], periods: list[Period], rng: random.Random,
                        single_kinds: tuple = ("year", "half")) -> list[Question]:
    """single_kinds: 개수·합계·날짜 조회에 쓸 기간 단위. 후보가 모자라면 'quarter'를 더한다(--quarters)."""
    idx = _Index(instances)
    cands: list[Question] = []
    single = [p for p in periods if p.kind in single_kinds]

    def q(qtype, subtype, ev, corp, text, answer, xs, ps):
        name, market = idx.corps[corp]
        return Question(
            qid="", qtype=qtype, subtype=subtype, event=ev, corp_code=corp, corp_name=name, market=market,
            question=text, answer_format=ANSWER_FORMAT[subtype], answer=answer,
            gold_evidence=[x.canonical for x in xs], gold_evidence_groups=[list(x.members) for x in xs],
            periods=[_p_dict(p) for p in ps], flags=_flags(xs),
        )

    for (corp, ev), _ in list(idx.by.items()):
        if not idx.has_event(corp, ev):
            continue
        name, _m = idx.corps[corp]
        evk = EVENT_KO[ev]
        for p in single:
            if idx.ambiguous(corp, ev, p):
                continue
            xs = idx.countable(corp, ev, p)
            fill = _fill(corp=name, period=p.label, ev=evk, amt=AMOUNT_KO.get(ev, ""))
            # 개수 집계 (0건 포함)
            cands.append(q("count", "count", ev, corp, rng.choice(TEMPLATES["count"]).format(**fill),
                           {"value": len(xs), "text": f"{len(xs)}건"}, xs, [p]))
            if not xs:
                continue
            # 단순 조회: 기간 내 첫 공시 날짜
            first = xs[0]
            if sum(1 for x in xs if x.date == first.date) == 1:
                cands.append(q("lookup", "lookup_date", ev, corp, rng.choice(TEMPLATES["lookup_date"]).format(**fill),
                               {"value": _fmt_date(first.date), "text": _fmt_date(first.date)}, [first], [p]))
            # 금액 합계: 모든 건에 금액이 있어야 함
            if ev in AMOUNT_EVENTS and all(x.amount_krw is not None for x in xs):
                total = sum(x.amount_krw for x in xs)
                cands.append(q("sum", "sum", ev, corp, rng.choice(TEMPLATES["sum"]).format(**fill),
                               {"value": total, "text": _fmt_won(total)}, xs, [p]))
        # 단순 조회: 특정일 공시 금액 (같은 날 같은 이벤트가 하나뿐인 건)
        if ev in AMOUNT_EVENTS:
            all_p = Period("ALL", "", min(p.begin for p in periods), max(p.end for p in periods), "all", True)
            xs_all = idx.countable(corp, ev, all_p)
            day_n = Counter(x.date for x in idx.by[(corp, ev)] if not x.orphan)
            for x in xs_all:
                if x.amount_krw is None or day_n[x.date] > 1:
                    continue
                text = rng.choice(TEMPLATES["lookup_amount"]).format(
                    **_fill(corp=name, date=_fmt_date_ko(x.date), ev=evk, amt=AMOUNT_KO_LOOKUP.get(ev, AMOUNT_KO[ev])))
                if len(x.members) > 1:  # 정정이 있으면 '공시에 나온 금액'이 원공시 값으로 읽히지 않게 명시 (R4)
                    text += " (정정 공시가 있으면 최종 정정 기준)"
                pd_ = Period("DAY", _fmt_date_ko(x.date), x.date, x.date, "day", True)
                cands.append(q("lookup", "lookup_amount", ev, corp, text,
                               {"value": x.amount_krw, "text": _fmt_won(x.amount_krw)}, [x], [pd_]))
        # 기간 비교
        for pa, pb in compare_pairs(periods):
            if idx.ambiguous(corp, ev, pa) or idx.ambiguous(corp, ev, pb):
                continue
            xa, xb = idx.countable(corp, ev, pa), idx.countable(corp, ev, pb)
            if not xa and not xb:
                continue
            choice = "A" if len(xa) > len(xb) else "B" if len(xb) > len(xa) else "tie"
            winner = pa.label if choice == "A" else pb.label if choice == "B" else "같음"
            text = rng.choice(TEMPLATES["compare"]).format(**_fill(corp=name, pa=pa.label, pb=pb.label, ev=evk))
            cands.append(q("compare", "compare", ev, corp, text,
                           {"choice": choice, "count_a": len(xa), "count_b": len(xb),
                            "text": f"{winner} ({pa.label} {len(xa)}건, {pb.label} {len(xb)}건)"},
                           xa + xb, [pa, pb]))
    return cands


# ====================================================================== 추출
def _pick(cands: list[Question], n: int, rng: random.Random, corp_use: Counter, max_per_corp: int,
          used_keys: set, zero_cap: float | None = None, tie_cap: float | None = None) -> list[Question]:
    """시장 교대 + 회사당 상한 + 같은 (회사, 이벤트, 기간) 중복 금지."""
    pool = cands[:]
    rng.shuffle(pool)
    # 근거가 2건 이상인 합계·비교 문항을 먼저 (단순 1건짜리만 쌓이지 않게)
    pool.sort(key=lambda c: 0 if len(c.gold_evidence) >= 2 or c.subtype not in ("sum",) else 1)
    by_market = defaultdict(list)
    for c in pool:
        by_market[c.market].append(c)
    order = sorted(by_market, key=lambda m: -len(by_market[m]))
    picked: list[Question] = []
    n_zero = n_tie = 0
    while len(picked) < n and any(by_market.values()):
        progressed = False
        for m in order:
            if len(picked) >= n:
                break
            lst = by_market[m]
            while lst:
                c = lst.pop(0)
                key = (c.corp_code, c.event, tuple(p["key"] for p in c.periods))
                if key in used_keys or corp_use[c.corp_code] >= max_per_corp:
                    continue
                if zero_cap is not None and c.flags["zero_answer"] and n_zero >= int(n * zero_cap):
                    continue
                if tie_cap is not None and c.answer.get("choice") == "tie" and n_tie >= max(1, int(n * tie_cap)):
                    continue
                picked.append(c)
                used_keys.add(key)
                corp_use[c.corp_code] += 1
                n_zero += c.flags["zero_answer"]
                n_tie += c.answer.get("choice") == "tie"
                progressed = True
                break
        if not progressed:
            break
    return picked


def capacity(cands: list[Question], allocation: dict = ALLOCATION) -> dict:
    """이벤트별 '쓸 수 있는 서로 다른 (회사, 기간) 조합 수'와 필요 문항 수.
    같은 (회사, 이벤트, 기간)은 유형을 통틀어 한 번만 쓰므로, 후보 수보다 이 값이 실제 상한에 가깝다."""
    out = {}
    for ev in EVENTS:
        keys = {(c.corp_code, tuple(p["key"] for p in c.periods)) for c in cands
                if c.event == ev and not c.flags["zero_answer"]}
        need = sum(row.get(ev, 0) for row in allocation.values())
        out[ev] = {"usable_keys_nonzero": len(keys), "needed": need,
                   "corps_with_event": len({c.corp_code for c in cands if c.event == ev and not c.flags["zero_answer"]}),
                   "tight": len(keys) < 2 * need}
    return out


def build_qa(
    disc: pd.DataFrame,
    major: pd.DataFrame | None,
    qa_begin: str = "20250701",
    qa_end: str = "20261130",
    allocation: dict = ALLOCATION,
    seed: int = 42,
    max_per_corp: int = 6,
    zero_cap: float = 0.2,
    tie_cap: float = 0.2,
    doc_lengths: dict[str, int] | None = None,
    quarters: bool = False,
) -> tuple[list[Question], dict]:
    """평가셋 생성. 반환: (문항 목록, 보고서 dict: 후보 수·이벤트별 여유(capacity)·부족분·대체 내역)

    qa_begin 기본값 2025-07-01: 분류기 학습 기간(2024-01~2025-06) 공시를 문항 근거에서 빼서,
    에이전트의 classify_event가 학습 때 본 문서로 이득을 보지 않게 한다. 데이터가 모자라면 앞당긴다.
    """
    rng = random.Random(seed)
    instances = build_event_instances(disc, major)
    periods = make_periods(qa_begin, qa_end)
    cands = generate_candidates(instances, periods, rng,
                                ("year", "half", "quarter") if quarters else ("year", "half"))
    by_cell = defaultdict(list)
    for c in cands:
        by_cell[(c.qtype, c.event)].append(c)

    corp_use: Counter = Counter()
    used: set = set()
    out: list[Question] = []
    report = {"seed": seed, "qa_period": [qa_begin, qa_end], "n_instances": len(instances),
              "candidates": {f"{k[0]}|{k[1]}": len(v) for k, v in sorted(by_cell.items())},
              "shortfall": {}, "refill": {}, "capacity": capacity(cands, allocation)}
    shortfall_by_type = Counter()
    for qtype, row in allocation.items():
        for ev, n in row.items():
            cell = by_cell[(qtype, ev)]
            if qtype == "lookup" and ev in AMOUNT_EVENTS:
                # 금액 조회와 날짜 조회를 반씩 (금액 후보가 훨씬 많아 한쪽으로 쏠리는 것 방지)
                amt = [c for c in cell if c.subtype == "lookup_amount"]
                dt = [c for c in cell if c.subtype == "lookup_date"]
                got = _pick(amt, n - n // 2, rng, corp_use, max_per_corp, used)
                got += _pick(dt, n - len(got), rng, corp_use, max_per_corp, used)
                got += _pick(amt, n - len(got), rng, corp_use, max_per_corp, used)
            else:
                got = _pick(cell, n, rng, corp_use, max_per_corp, used,
                            zero_cap if qtype == "count" else None, tie_cap if qtype == "compare" else None)
            out += got
            if len(got) < n:
                report["shortfall"][f"{qtype}|{ev}"] = n - len(got)
                shortfall_by_type[qtype] += n - len(got)
    # 부족분은 같은 유형의 다른 이벤트에서 채운다 (유형 비율 유지, 이벤트 비율은 보고서에 기록)
    for qtype, short in shortfall_by_type.items():
        rest = [c for ev in EVENTS for c in by_cell[(qtype, ev)]]
        got = _pick(rest, short, rng, corp_use, max_per_corp, used,
                    zero_cap if qtype == "count" else None, tie_cap if qtype == "compare" else None)
        out += got
        for c in got:
            report["refill"][f"{qtype}|{c.event}"] = report["refill"].get(f"{qtype}|{c.event}", 0) + 1
        if len(got) < short:
            report.setdefault("unfilled", {})[qtype] = short - len(got)

    if doc_lengths:
        for c in out:
            ls = [doc_lengths[r] for r in c.gold_evidence if r in doc_lengths]
            c.doc_len_chars = float(sum(ls) / len(ls)) if ls else None
    out.sort(key=lambda c: (QTYPES.index(c.qtype), EVENTS.index(c.event), c.corp_name))
    for i, c in enumerate(out, 1):
        c.qid = f"q{i:03d}"
    report["n_questions"] = len(out)
    report["by_type"] = dict(Counter(c.qtype for c in out))
    report["by_event"] = dict(Counter(c.event for c in out))
    report["by_market"] = dict(Counter(c.market for c in out))
    report["flags"] = {k: sum(bool(c.flags[k]) for c in out) for k in ("has_correction", "amount_changed", "link_low_conf", "zero_answer")}
    return out, report


def _largest_remainder(sizes: dict, n: int, rng: random.Random) -> dict:
    total = sum(sizes.values())
    quota = {k: n * v / total for k, v in sizes.items()} if total else {k: 0 for k in sizes}
    base = {k: int(v) for k, v in quota.items()}
    keys = list(sizes)
    rng.shuffle(keys)
    keys.sort(key=lambda k: -(quota[k] - base[k]))
    for k in keys[: n - sum(base.values())]:
        base[k] += 1
    return base


def split_dev_eval(qs: list[Question], n_dev: int = N_DEV, seed: int = 42) -> list[Question]:
    """2단계 층화: 먼저 질문 유형별 개발 몫(비율대로, 최대 나머지 방식), 그 안에서 이벤트별 몫.
    유형 비율은 정확히 지키고 이벤트 비율은 반올림 범위에서 지킨다."""
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for q in qs:
        by_type[q.qtype].append(q)
    type_quota = _largest_remainder({t: len(v) for t, v in by_type.items()}, n_dev, rng)
    for t, tqs in by_type.items():
        cells = defaultdict(list)
        for q in tqs:
            cells[q.event].append(q)
        ev_quota = _largest_remainder({e: len(v) for e, v in cells.items()}, type_quota[t], rng)
        for e, v in cells.items():
            v = v[:]
            rng.shuffle(v)
            for i, q in enumerate(v):
                q.split = "dev" if i < ev_quota[e] else "eval"
    return qs


# ====================================================================== 저장·불러오기
def save_jsonl(qs: list[Question] | list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q.to_dict() if isinstance(q, Question) else q, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


REVIEW_SAMPLE = {"sum": 10, "count": 10, "lookup": 5, "compare": 5}  # '높음' 전부 + 유형별 무작위 표본


def review_sheet(qs: list[Question], seed: int = 42) -> pd.DataFrame:
    """수동 검수용 표. 검수자가 ok/수정/삭제와 메모를 채운다.
    review_sample=True 인 문항(우선순위 '높음' 전부 + REVIEW_SAMPLE 유형별 표본)만 보면 된다."""
    rows = []
    for q in qs:
        rows.append({
            "qid": q.qid, "split": q.split, "qtype": QTYPE_KO[q.qtype], "event": q.event, "market": q.market,
            "question": q.question, "gold_answer": q.answer["text"],
            "gold_evidence": " ".join(q.gold_evidence),
            "dart_links": " ".join(f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={r}" for r in q.gold_evidence[:5]),
            "has_correction": q.flags["has_correction"], "amount_changed": q.flags["amount_changed"],
            "link_low_conf": q.flags["link_low_conf"],
            "review_priority": "높음" if (q.flags["link_low_conf"] or q.flags["amount_changed"]) else
                               "중간" if q.flags["has_correction"] or q.qtype == "sum" else "낮음",
            "verdict": "", "note": "",
        })
    df = pd.DataFrame(rows)
    rng = random.Random(seed)
    df.insert(1, "review_sample", df["review_priority"] == "높음")
    for qtype, k in REVIEW_SAMPLE.items():
        pool = list(df.index[(df["qtype"] == QTYPE_KO[qtype]) & ~df["review_sample"]])
        for i in rng.sample(pool, min(k, len(pool))):
            df.at[i, "review_sample"] = True
    return df
