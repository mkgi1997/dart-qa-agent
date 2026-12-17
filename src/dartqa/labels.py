"""공시 제목(report_nm)으로 만드는 약지도 라벨과 정정 표시.

라벨은 제목에서만 만들고, 분류기 입력에는 제목을 넣지 않는다(라벨 누수 방지).
규칙은 '포함하면 이벤트, 단 비슷하지만 다른 공시는 제외' 방식이며, 제외 목록은 일부러 명시해 리포트에 그대로 옮길 수 있게 했다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

EVENTS = [
    "유상증자결정",
    "전환사채권발행결정",
    "자기주식취득결정",
    "단일판매·공급계약체결",
    "최대주주변경",
]
OTHER = "기타"
LABELS = EVENTS + [OTHER]

# 제목 앞의 대괄호 표시: [기재정정], [첨부정정], [첨부추가], [변경등록], [연장결정], [발행조건확정], [정정명령부과], [정정제출요구], [철회] 등
_PREFIX_RE = re.compile(r"^\s*\[([^\]]+)\]\s*")
_DOTS_RE = re.compile(r"[·ㆍ•‧∙・]")
_SUBSIDIARY_RE = re.compile(r"\(자회사의주요경영사항\)|자회사의주요경영사항")
_AUTONOMOUS_RE = re.compile(r"\(자율공시\)")

# (라벨, 포함 패턴, 제외 패턴들) — 공백 제거·가운뎃점 통일 후 비교
_RULES: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
    # '유무상증자결정'은 유상증자를 포함하므로 유상증자결정으로 본다. '무상증자결정'만 있는 것은 기타.
    ("유상증자결정", ("유상증자결정", "유무상증자결정"), ()),
    ("전환사채권발행결정", ("전환사채권발행결정",), ()),  # 교환사채·신주인수권부사채는 패턴이 달라 자동 제외
    ("자기주식취득결정", ("자기주식취득결정",), ("신탁계약", "결과보고")),
    ("단일판매·공급계약체결", ("단일판매·공급계약체결",), ("해지",)),
    ("최대주주변경", ("최대주주변경",), ("수반하는", "소유주식")),
]


def normalize_title(title: str) -> str:
    t = _DOTS_RE.sub("·", title)
    return re.sub(r"\s+", "", t)


def split_prefixes(report_nm: str) -> tuple[list[str], str]:
    """'[기재정정]주요사항보고서(유상증자결정)' → (['기재정정'], '주요사항보고서(유상증자결정)')"""
    prefixes = []
    rest = report_nm
    while True:
        m = _PREFIX_RE.match(rest)
        if not m:
            break
        prefixes.append(m.group(1).strip())
        rest = rest[m.end():]
    return prefixes, rest.strip()


@dataclass
class TitleInfo:
    label: str
    prefixes: str          # '기재정정|첨부정정' 형태
    is_correction: bool    # 이 공시 자체가 정정 공시인가 (제목에 '정정' 표시)
    is_withdrawn: bool     # [철회]
    is_subsidiary: bool    # '자회사의 주요경영사항' (회사 본인의 결정이 아님 → QA 집계에서 제외 권장)
    is_autonomous: bool    # (자율공시)
    later_corrected: bool  # 비고(rm)에 '정' → 이후 정정 공시가 나온 원공시
    later_withdrawn: bool  # 비고(rm)에 '철' → 이후 철회된 공시
    base_title: str        # 접두 표시를 뗀 원제목

    def to_dict(self) -> dict:
        return asdict(self)


def label_title(report_nm: str) -> str:
    _, base = split_prefixes(report_nm)
    norm = normalize_title(base)
    for label, includes, excludes in _RULES:
        if any(i in norm for i in includes) and not any(x in norm for x in excludes):
            return label
    return OTHER


def parse_title(report_nm: str, rm: str = "") -> TitleInfo:
    prefixes, base = split_prefixes(report_nm)
    norm = normalize_title(base)
    return TitleInfo(
        label=label_title(report_nm),
        prefixes="|".join(prefixes),
        is_correction=any("정정" in p for p in prefixes),
        is_withdrawn=any("철회" in p for p in prefixes),
        is_subsidiary=bool(_SUBSIDIARY_RE.search(norm)),
        is_autonomous=bool(_AUTONOMOUS_RE.search(norm)),
        later_corrected="정" in (rm or ""),
        later_withdrawn="철" in (rm or ""),
        base_title=base,
    )
