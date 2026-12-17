"""QA 답변 파싱 규칙. 모든 시스템(A·B·C·C-1)에 같은 규칙을 적용한다.

시스템은 노트북 00의 규약대로 {"final_answer": "...", "evidence": ["접수번호", ...]}를 낸다.
final_answer는 문항마다 주어지는 answer_format(예: "N건")을 따라 **핵심 값을 맨 앞에** 쓰게 한다.
파서는 그 규칙을 전제로 하되, 앞에 없으면 본문 전체에서 첫 번째 값을 찾는다(관대한 대체 규칙).

| 문항 유형 | 파싱 대상 | 규칙 |
|---|---|---|
| count | 정수 | 'N건/번/회' 첫 출현('제3회', '1회차'는 제외). 없고 '없'이 있으면 0 |
| sum, lookup_amount | 원 단위 정수 | '1조 2,500억 원', '125,000,000,000원', '50,000백만원', '1,250.5억원' 등. 첫 금액 |
| lookup_date | YYYY-MM-DD | '2026-03-04', '2026.3.4', '2026년 3월 4일' |
| compare | 선택 + 두 기간의 건수 | 먼저 나온 기간 이름(또는 '같/동일')이 선택, '<기간> N건'으로 각 건수 |
"""
from __future__ import annotations

import re

RCEPT_RE = re.compile(r"(?<!\d)(\d{14})(?!\d)")

# ------------------------------------------------------------------ 근거
def extract_rcept_nos(evidence, fallback_text: str = "") -> list[str]:
    """evidence 목록(문자열·숫자 섞임 허용)에서 14자리 접수번호를 순서대로 중복 없이 뽑는다.
    evidence가 None(JSON 파싱 실패 등)이면 fallback_text(원출력)에서 찾는다."""
    if evidence is None:
        items = [fallback_text or ""]
    elif isinstance(evidence, (list, tuple)):
        items = [str(e) for e in evidence]
    else:
        items = [str(evidence)]
    out: list[str] = []
    for it in items:
        for m in RCEPT_RE.findall(it):
            if m not in out:
                out.append(m)
    return out


# ------------------------------------------------------------------ 건수
_COUNT_HEAD_RE = re.compile(r"^\s*(?:답\s*[:：]\s*)?(?:총\s*|모두\s*)?(\d+)\s*(?:건|번|회|차례)(?!차)")
_COUNT_ANY_RE = re.compile(r"(?<![제\d])(\d+)\s*(?:건|번|회|차례)(?!차)")
_NONE_RE = re.compile(r"없(?:습니다|었|어|음|다)|0\s*(?:건|번|회)")


def parse_count(text: str) -> int | None:
    if not text:
        return None
    m = _COUNT_HEAD_RE.search(text) or _COUNT_ANY_RE.search(text)
    if m:
        return int(m.group(1))
    if _NONE_RE.search(text):
        return 0
    return None


# ------------------------------------------------------------------ 금액
_UNIT = {"조": 10**12, "억": 10**8, "천만": 10**7, "백만": 10**6, "만": 10**4, "천": 10**3, "": 1}
_NUM = r"\d[\d,]*(?:\.\d+)?"
_UNITS = r"(?:조|억|천만|백만|만|천)"
# 단위가 붙은 수의 연속 + (선택) 단위 없는 끝수 + '원'
_AMOUNT_WON_RE = re.compile(rf"(?:{_NUM}\s*{_UNITS}\s*)*{_NUM}\s*{_UNITS}?\s*원")
# '원'이 빠진 경우: 조/억 단위가 하나 이상 있어야 금액으로 인정
_AMOUNT_NOWON_RE = re.compile(rf"(?:{_NUM}\s*{_UNITS}\s*)*{_NUM}\s*(?:조|억)(?:\s*{_NUM}\s*{_UNITS})*")
_PART_RE = re.compile(rf"({_NUM})\s*({_UNITS})?")


def _amount_value(span: str) -> int | None:
    total = 0.0
    found = False
    for num, unit in _PART_RE.findall(span):
        try:
            v = float(num.replace(",", ""))
        except ValueError:
            continue
        total += v * _UNIT[unit or ""]
        found = True
    return int(round(total)) if found else None


_TOTAL_KW_RE = re.compile(r"(?:합계|총액|총합|합산|총)\s*[:은는이가]?\s*(?:금액\s*[:은는]?\s*)?")


def parse_amount_krw(text: str) -> int | None:
    """첫 금액. 단 '합계/총액 …원' 이 있으면 그 금액을 쓴다(항목별 금액을 나눠 답한 경우)."""
    if not text:
        return None
    for m in _TOTAL_KW_RE.finditer(text):
        a = _AMOUNT_WON_RE.match(text, m.end())
        if a:
            return _amount_value(a.group(0))
    for rx in (_AMOUNT_WON_RE, _AMOUNT_NOWON_RE):
        m = rx.search(text)
        if m:
            return _amount_value(m.group(0))
    return None


# ------------------------------------------------------------------ 날짜
_DATE_RES = [
    re.compile(r"(20\d{2})\s*[-./]\s*(\d{1,2})\s*[-./]\s*(\d{1,2})"),
    re.compile(r"(20\d{2})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일"),
    re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)"),
]


def parse_date(text: str) -> str | None:
    if not text:
        return None
    best = None
    for rx in _DATE_RES:
        m = rx.search(text)
        if m and (best is None or m.start() < best[0]):
            y, mo, d = (int(g) for g in m.groups())
            if 1 <= mo <= 12 and 1 <= d <= 31:
                best = (m.start(), f"{y:04d}-{mo:02d}-{d:02d}")
    return best[1] if best else None


# ------------------------------------------------------------------ 기간 비교
_TIE_RE = re.compile(r"같|동일|차이\s*(?:가\s*)?없")


def _first_pos(text: str, aliases: list[str]) -> int | None:
    pos = [text.find(a) for a in aliases if a and a in text]
    return min(pos) if pos else None


def parse_compare(text: str, aliases_a: list[str], aliases_b: list[str]) -> dict:
    """→ {"choice": "A"|"B"|"tie"|None, "count_a": int|None, "count_b": int|None}

    선택은 첫 문장(첫 괄호·마침표 이전)에서 판단하고, 거기서 못 찾으면 전체에서 판단한다.
    """
    out = {"choice": None, "count_a": None, "count_b": None}
    if not text:
        return out
    head = re.split(r"[(\n.。]", text, maxsplit=1)[0]
    for scope in (head, text):
        cand = []
        pa, pb = _first_pos(scope, aliases_a), _first_pos(scope, aliases_b)
        mt = _TIE_RE.search(scope)
        if pa is not None:
            cand.append((pa, "A"))
        if pb is not None:
            cand.append((pb, "B"))
        if mt:
            cand.append((mt.start(), "tie"))
        if cand:
            # 첫 문장에 두 기간이 다 나오면 '더 많' 앞의 기간을 우선
            if scope is head and pa is not None and pb is not None and not mt:
                mm = re.search(r"더\s*많|많았|많습니다|많음", scope)
                if mm:
                    before = [(p, c) for p, c in cand if p < mm.start()]
                    if before:
                        out["choice"] = max(before)[1]
                        break
            out["choice"] = min(cand)[1]
            break
    for key, aliases in (("count_a", aliases_a), ("count_b", aliases_b)):
        for a in sorted(aliases, key=len, reverse=True):
            m = re.search(re.escape(a) + r"[^\d,()]{0,6}?(\d+)\s*(?:건|번|회)", text)
            if m:
                out[key] = int(m.group(1))
                break
    return out
