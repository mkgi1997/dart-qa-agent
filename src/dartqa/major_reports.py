"""OpenDART 주요사항보고서 주요정보(DS005) API: 금액 합계 정답 계산용 구조화 데이터.

단일판매·공급계약체결, 최대주주변경은 거래소 수시공시라 DS005에 없다.
→ QA의 '금액 합계' 문항은 아래 세 이벤트(+유무상증자)로 한정하는 것을 권장한다.
엔드포인트 이름은 OpenDART 개발가이드(DS005) 기준이며, 첫 실행 때 응답으로 다시 확인한다.
"""
from __future__ import annotations

ENDPOINTS: dict[str, dict] = {
    "piicDecsn.json": {
        "event": "유상증자결정",
        "desc": "유상증자 결정",
        # 자금조달 목적별 금액(원)의 합 = 조달 총액
        "amount_fields": ["fdpp_fclt", "fdpp_bsninh", "fdpp_op", "fdpp_dtrp", "fdpp_ocsa", "fdpp_etc"],
    },
    "pifricDecsn.json": {
        "event": "유상증자결정",
        "desc": "유무상증자 결정",
        "amount_fields": ["fdpp_fclt", "fdpp_bsninh", "fdpp_op", "fdpp_dtrp", "fdpp_ocsa", "fdpp_etc"],
    },
    "cvbdIsDecsn.json": {
        "event": "전환사채권발행결정",
        "desc": "전환사채권 발행결정",
        "amount_fields": ["bd_fta"],  # 사채의 권면(전자등록)총액(원)
    },
    "tsstkAqDecsn.json": {
        "event": "자기주식취득결정",
        "desc": "자기주식 취득 결정",
        "amount_fields": ["aqpln_prc_ostk", "aqpln_prc_estk"],  # 취득예정금액(보통+기타, 원)
    },
}


def parse_amount(v) -> int | None:
    """'1,234,000' → 1234000, '-'·''·None → None, '(1,000)' → -1000"""
    if v is None:
        return None
    s = str(v).strip().replace(",", "").replace(" ", "")
    if s in ("", "-", "–"):
        return None
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    try:
        n = int(float(s))
    except ValueError:
        return None
    return -n if neg else n


def amount_of(row: dict, endpoint: str) -> int | None:
    vals = [parse_amount(row.get(f)) for f in ENDPOINTS[endpoint]["amount_fields"]]
    vals = [v for v in vals if v is not None]
    return sum(vals) if vals else None
