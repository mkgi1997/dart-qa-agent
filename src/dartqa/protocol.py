"""모델 출력 JSON 규약과 형식 판정 (notebooks/00 과 같은 규약·같은 판정 범주).

- 도구 호출: {"tool": "<이름>", "arguments": {...}}
- 최종 답:   {"final_answer": "<답>", "evidence": ["<rcept_no>", ...]}

판정 범주: ok / ok_wrapped(코드블록·앞뒤 문장 붙음·도구 이름 중복 키, 관대 기준 성공) /
           no_json / invalid_json / bad_schema / unknown_tool / missing_arg / bad_arg (형식 실패)
RAG(A·B)도 최종 답을 같은 형식으로 내게 해, 채점과 형식 실패 집계를 모든 시스템에서 같게 한다.
"""
from __future__ import annotations

import json
import re

DATE_RE = r"^\d{4}-\d{2}-\d{2}$"
RCEPT_RE = r"^\d{14}$"

TOOL_SPECS: dict[str, dict] = {
    "search_disclosure": {
        "description": "공시 본문 청크를 키워드로 검색한다. 구체적 내용(금액, 조건, 상대방, 목적 등)을 찾을 때 쓴다. "
                       "rcept_no 를 주면 그 공시 안에서만 찾는다.",
        "parameters": {
            "query": {"type": "string", "required": True},
            "rcept_no": {"type": "string", "required": False, "pattern": RCEPT_RE},
            "corp_name": {"type": "string", "required": False},
            "start_date": {"type": "string", "required": False, "pattern": DATE_RE},
            "end_date": {"type": "string", "required": False, "pattern": DATE_RE},
            "top_k": {"type": "integer", "required": False},
        },
    },
    "classify_event": {
        "description": "공시 본문을 분류기로 읽어 어떤 이벤트인지 판별한다. "
                       "corp_name(+start_date, end_date)을 주면 그 회사·기간 공시를 모두 분류해 이벤트로 분류된 공시만 "
                       "'접수번호 날짜 제목 라벨 확률' 목록으로 돌려준다(개수 세기·첫 공시 찾기에 쓴다). "
                       "event_type 을 함께 주면 그 이벤트 원공시만 남기고 count(건수)를 준다. "
                       "rcept_nos(접수번호 목록, 최대 30건), rcept_no(접수번호 하나), text 로 몇 건만 분류할 수도 있다. "
                       "라벨: 유상증자결정, 전환사채권발행결정, 자기주식취득결정, 단일판매·공급계약체결, 최대주주변경, 기타",
        "parameters": {
            "corp_name": {"type": "string", "required": False},
            "start_date": {"type": "string", "required": False, "pattern": DATE_RE},
            "end_date": {"type": "string", "required": False, "pattern": DATE_RE},
            "event_type": {"type": "string", "required": False},
            "rcept_nos": {"type": "array", "required": False, "items_pattern": RCEPT_RE},
            "rcept_no": {"type": "string", "required": False, "pattern": RCEPT_RE},
            "text": {"type": "string", "required": False},
        },
        "one_of": ["corp_name", "rcept_nos", "rcept_no", "text"],
    },
    "list_disclosures": {
        "description": "회사와 기간으로 공시 목록(접수번호, 날짜, 제목)을 조회한다. 개수 세기·기간 비교에 쓴다.",
        "parameters": {
            "corp_name": {"type": "string", "required": True},
            "start_date": {"type": "string", "required": True, "pattern": DATE_RE},
            "end_date": {"type": "string", "required": True, "pattern": DATE_RE},
            "event_type": {"type": "string", "required": False},
        },
    },
    "calculator": {
        "description": "사칙연산 식을 계산한다. 금액 합계·차이·비율 계산에 쓴다.",
        "parameters": {"expression": {"type": "string", "required": True, "pattern": r"^[\d\s\.\+\-\*/\(\)]+$"}},
    },
}

FAIL_CATEGORIES = ("no_json", "invalid_json", "bad_schema", "unknown_tool", "missing_arg", "bad_arg")
_TYPES = {"string": str, "integer": int, "array": list}
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)


def tools_text(specs: dict[str, dict]) -> str:
    lines = []
    for name, t in specs.items():
        args = ", ".join(f'{k}: {v["type"]}{"" if v["required"] else " (선택)"}' for k, v in t["parameters"].items())
        lines.append(f"- {name}({args}): {t['description']}")
    return "\n".join(lines)


def extract_json(text: str):
    """(객체 또는 None, 원문이 순수 JSON인가, 오류범주)"""
    s = (text or "").strip()
    try:
        return json.loads(s), True, None
    except json.JSONDecodeError:
        pass
    s2 = _FENCE_RE.sub("", s).strip()
    start = s2.find("{")
    if start < 0:
        return None, False, "no_json"
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(s2[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(s2[start:i + 1]), False, None
                except json.JSONDecodeError:
                    return None, False, "invalid_json"
    return None, False, "invalid_json"


def validate(obj, specs: dict[str, dict] | None = None, allow_tools: bool = True):
    """(범주, 상세). allow_tools=False 이면 final_answer 만 허용 (RAG)."""
    specs = TOOL_SPECS if specs is None else specs
    if not isinstance(obj, dict):
        return "bad_schema", "객체가 아님"
    if "tool" in obj:
        if not allow_tools:
            return "bad_schema", "도구 호출 불가 (RAG)"
        if set(obj) - {"tool", "arguments"} or not isinstance(obj.get("arguments", {}), dict):
            return "bad_schema", f"키: {sorted(obj)} (도구 호출은 tool, arguments 두 키만)"
        name, args = obj["tool"], obj.get("arguments", {})
        if name not in specs:
            return "unknown_tool", str(name)
        spec = specs[name]
        for k, v in spec["parameters"].items():
            if v["required"] and k not in args:
                return "missing_arg", k
        if spec.get("one_of") and not any(args.get(k) not in (None, "", []) for k in spec["one_of"]):
            return "missing_arg", "|".join(spec["one_of"])
        for k, val in args.items():
            p = spec["parameters"].get(k)
            if p is None:
                return "bad_arg", f"모르는 인자 {k}"
            if not isinstance(val, _TYPES[p["type"]]) or isinstance(val, bool):
                return "bad_arg", f"{k} 타입 {type(val).__name__}"
            if "pattern" in p and not re.match(p["pattern"], str(val)):
                hint = " (접수번호는 14자리 숫자, 목록 결과의 첫 열)" if p["pattern"] == RCEPT_RE else ""
                return "bad_arg", f"{k} 형식 '{val}'{hint}"
            if "items_pattern" in p and (not val or not all(re.match(p["items_pattern"], str(x)) for x in val)):
                return "bad_arg", f"{k} 항목 형식"
        return "ok", name
    if "final_answer" in obj:
        ev = obj.get("evidence", [])
        if not isinstance(obj["final_answer"], str) or not isinstance(ev, list):
            return "bad_schema", "final_answer/evidence 타입"
        return "ok", "final_answer"
    return "bad_schema", f"키: {sorted(obj)}"


_REDUNDANT_NAME_KEYS = ("tool_name", "name", "function")


def judge(text: str, specs: dict[str, dict] | None = None, allow_tools: bool = True) -> dict:
    obj, pure, err = extract_json(text)
    if err:
        return {"category": err, "detail": "", "action": None, "obj": None}
    if isinstance(obj, dict) and "tool" in obj:  # 도구 이름을 한 번 더 적은 키는 관대 기준으로 허용(12/3 실데이터에서 관찰)
        extra = {k for k in obj if k in _REDUNDANT_NAME_KEYS and obj[k] == obj["tool"]}
        if extra:
            obj, pure = {k: v for k, v in obj.items() if k not in extra}, False
    cat, detail = validate(obj, specs, allow_tools)
    if cat == "ok" and not pure:
        cat = "ok_wrapped"
    action = detail if cat in ("ok", "ok_wrapped") else None
    return {"category": cat, "detail": detail, "action": action, "obj": obj}


def clean_evidence(ev) -> list[str]:
    """evidence 목록에서 14자리 접수번호만 추려 순서 유지·중복 제거."""
    out = []
    for x in ev or []:
        for m in re.findall(r"\d{14}", str(x)):
            if m not in out:
                out.append(m)
    return out
