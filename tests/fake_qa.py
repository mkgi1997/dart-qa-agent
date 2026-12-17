"""QA 생성·채점 시험용 가짜 공시 목록과 주요사항(DS005) 금액. 실제 DART 데이터가 아니다."""
from __future__ import annotations

import random

import pandas as pd

from dartqa.collect import enrich_disclosures

EVENT_TITLES = {
    "유상증자결정": "주요사항보고서(유상증자결정)",
    "전환사채권발행결정": "주요사항보고서(전환사채권발행결정)",
    "자기주식취득결정": "주요사항보고서(자기주식취득결정)",
    "단일판매·공급계약체결": "단일판매ㆍ공급계약체결",
    "최대주주변경": "최대주주변경",
}
AMOUNT_EP = {"유상증자결정": "piicDecsn.json", "전환사채권발행결정": "cvbdIsDecsn.json", "자기주식취득결정": "tsstkAqDecsn.json"}


def make_fake(n_corps: int = 40, seed: int = 0, begin_year: int = 2024) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = random.Random(seed)
    items, major = [], []
    seq = 0

    def rno(dt):
        nonlocal seq
        seq += 1
        return f"{dt}{seq:06d}"

    for i in range(n_corps):
        corp = f"{90000000 + i:08d}"
        cls = "Y" if i % 2 == 0 else "K"
        name = f"가짜기업{i:02d}"
        for _ in range(rng.randint(6, 14)):
            ev = rng.choice(list(EVENT_TITLES))
            y = rng.choice(range(begin_year, 2027))
            m = rng.randint(1, 11 if y == 2026 else 12)
            d = rng.randint(1, 28)
            dt = f"{y}{m:02d}{d:02d}"
            orig = rno(dt)
            fix = rng.random() < 0.25
            withdrawn = rng.random() < 0.03
            items.append(dict(corp_code=corp, corp_name=name, stock_code=f"{i:06d}", corp_cls=cls,
                              report_nm=EVENT_TITLES[ev], rcept_no=orig, flr_nm=name, rcept_dt=dt,
                              rm=("정" if fix else "") + ("철" if withdrawn else ""), pblntf_ty="B"))
            amount = rng.randint(10, 3000) * 10**8
            if ev in AMOUNT_EP:
                major.append(dict(rcept_no=orig, corp_code=corp, endpoint=AMOUNT_EP[ev], event=ev, amount_krw=amount))
            if fix:
                fdt = f"{y}{m:02d}{min(d + 3, 28):02d}"
                cno = rno(fdt)
                items.append(dict(corp_code=corp, corp_name=name, stock_code=f"{i:06d}", corp_cls=cls,
                                  report_nm="[기재정정]" + EVENT_TITLES[ev], rcept_no=cno, flr_nm=name,
                                  rcept_dt=fdt, rm="", pblntf_ty="B"))
                if ev in AMOUNT_EP:
                    major.append(dict(rcept_no=cno, corp_code=corp, endpoint=AMOUNT_EP[ev], event=ev,
                                      amount_krw=amount + rng.choice([0, 5 * 10**8])))
        # 기타 공시 약간
        for _ in range(3):
            dt = f"2026{rng.randint(1, 11):02d}{rng.randint(1, 28):02d}"
            items.append(dict(corp_code=corp, corp_name=name, stock_code=f"{i:06d}", corp_cls=cls,
                              report_nm="주요사항보고서(자기주식처분결정)", rcept_no=rno(dt), flr_nm=name,
                              rcept_dt=dt, rm="", pblntf_ty="B"))
    return enrich_disclosures(items), pd.DataFrame(major)
