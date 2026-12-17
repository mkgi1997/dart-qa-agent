"""에이전트 도구 4개: search_disclosure, classify_event, list_disclosures, calculator.

도구 결과는 JSON 직렬화 가능한 dict 이며, 모델 문맥(T4 메모리)을 아끼려고 Toolbox 가 길이를 자른다.
classify_event 의 분류기는 EventClassifier 인터페이스만 맞추면 바꿔 끼울 수 있다.
분류기 학습 전에는 TitleRuleClassifier(제목 규칙)로 대신한다. ※ 이 임시 구현은 제목을 쓰므로
최종 C vs C-1 비교에는 반드시 본문 분류기(TF-IDF+LR 또는 klue/roberta-base)로 바꿔서 돌린다.
"""
from __future__ import annotations

import ast
import json
import operator
import re
from typing import Callable, Protocol

import pandas as pd

from .labels import EVENTS, LABELS, OTHER, label_title, normalize_title
from .protocol import TOOL_SPECS
from .retrieval import Retriever, _ymd, norm_corp


# ---------------------------------------------------------------- 분류기 인터페이스
class EventClassifier(Protocol):
    name: str
    def predict(self, text: str) -> tuple[str, float]: ...


class TitleRuleClassifier:
    """임시 분류기: 본문 앞부분(표지·첫 제목)에서 이벤트명을 규칙으로 찾는다. 확률은 규칙 일치 시 1.0.

    rcept_no 가 주어지면 DisclosureDB 가 제목(report_nm)을 앞에 붙여 넘긴다.
    """
    name = "title_rule"

    def predict(self, text: str) -> tuple[str, float]:
        head = "\n".join(text.splitlines()[:5])
        lab = label_title(head)
        if lab == OTHER:  # 본문 첫 줄에 이벤트명이 공백·괄호와 함께 있는 경우: '유상증자 결정'
            norm = normalize_title(head)
            for ev in EVENTS:
                if normalize_title(ev) in norm:
                    return ev, 1.0
        return lab, 1.0


# ---------------------------------------------------------------- 계산기
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_calc(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("허용되지 않은 식")
    if len(expr) > 200:
        raise ValueError("식이 너무 김")
    return ev(ast.parse(expr.replace(",", ""), mode="eval"))


# ---------------------------------------------------------------- 공시 DB
class DisclosureDB:
    """disclosures.csv(목록) + 청크 검색기 + 원문 텍스트 조회 + 분류기.

    event_source: list_disclosures 의 event_type 필터에 쓸 라벨
      None         event_type 필터를 쓰지 않음(기본, 2026-12-01 결정). 이벤트 판별은 classify_event 몫이라
                   C vs C-1 에서 분류기 기여가 드러난다. 도구 명세에서도 event_type 인자를 숨긴다.
      'title'      제목 규칙 라벨(disclosures.csv 의 label 열) — 비교 실험용
      'classifier' 분류기 예측 라벨(pred_col 열, 분류기 학습 후 미리 계산해 넣는다) — 비교 실험용
    """

    def __init__(self, disclosures: pd.DataFrame, retriever: Retriever | None = None,
                 classifier: EventClassifier | None = None, text_lookup: Callable[[str], str | None] | None = None,
                 event_source: str | None = None, pred_col: str = "event_pred",
                 exclude_subsidiary: bool = False):
        df = disclosures.copy()
        df["rcept_no"] = df["rcept_no"].astype(str)
        df["rcept_dt"] = df["rcept_dt"].astype(str)
        if exclude_subsidiary and "is_subsidiary" in df:
            df = df[~df["is_subsidiary"].astype(str).str.lower().isin(["true", "1"])]
        df["_corp"] = df["corp_name"].map(norm_corp)
        self.df = df.sort_values(["rcept_dt", "rcept_no"]).reset_index(drop=True)
        self.by_rcept = self.df.drop_duplicates("rcept_no").set_index("rcept_no")
        self.retriever = retriever
        self.classifier = classifier or TitleRuleClassifier()
        self.text_lookup = text_lookup
        self.event_source = event_source
        self.pred_col = pred_col
        self.corp_names = sorted(self.df["corp_name"].dropna().unique())

    # ----- 회사명 해석
    def resolve_corp(self, name: str) -> tuple[str | None, list[str]]:
        n = norm_corp(name)
        exact = self.df.loc[self.df["_corp"] == n, "corp_name"]
        if len(exact):
            return exact.iloc[0], []
        cands = [c for c in self.corp_names if n and (n in norm_corp(c) or norm_corp(c) in n)]
        if len(cands) == 1:
            return cands[0], []
        return None, cands[:5]

    @staticmethod
    def _fmt_date(d: str) -> str:
        return f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 else d

    # ----- 도구
    def list_disclosures(self, corp_name: str, start_date: str, end_date: str, event_type: str | None = None,
                         limit: int = 120) -> dict:
        corp, cands = self.resolve_corp(corp_name)
        if corp is None:
            return {"error": f"회사를 찾지 못함: {corp_name}", "candidates": cands}
        b, e = _ymd(start_date), _ymd(end_date)
        m = (self.df["corp_name"] == corp) & (self.df["rcept_dt"] >= (b or "0")) & (self.df["rcept_dt"] <= (e or "9"))
        if event_type:
            if self.event_source is None:
                return {"error": "event_type 필터를 쓸 수 없음. event_type 없이 조회한 뒤 제목을 보고 판단하라."}
            ev = _match_label(event_type)
            if ev is None:
                return {"error": f"알 수 없는 event_type: {event_type}", "allowed": LABELS}
            col = "label" if self.event_source == "title" else self.pred_col
            m &= self.df[col] == ev
        rows = self.df[m]
        # 한 줄 문자열 '접수번호 날짜 제목' (JSON 객체보다 짧아 긴 목록도 문맥에 들어간다. 제목 뒤 공백 제거)
        items = [f"{r.rcept_no} {self._fmt_date(r.rcept_dt)} {' '.join(str(r.report_nm).split())}"
                 for r in rows.head(limit).itertuples()]
        return {"corp_name": corp, "count": int(len(rows)), "columns": "접수번호 날짜 제목", "items": items,
                "truncated": len(rows) > limit}

    def search_disclosure(self, query: str, corp_name: str | None = None, start_date: str | None = None,
                          end_date: str | None = None, top_k: int = 5, rcept_no: str | None = None) -> dict:
        if self.retriever is None:
            return {"error": "검색 색인이 없음"}
        corp = None
        if corp_name:
            corp, cands = self.resolve_corp(corp_name)
            if corp is None:
                return {"error": f"회사를 찾지 못함: {corp_name}", "candidates": cands}
        top_k = max(1, min(int(top_k or 5), 10))
        filters = {"rcept_no": rcept_no} if rcept_no else {"corp_name": corp, "start_date": start_date, "end_date": end_date}
        hits = self.retriever.search(query, top_k=top_k, **filters)
        if rcept_no and not hits:
            return {"error": f"이 접수번호의 본문이 색인에 없음: {rcept_no}"}
        # 한 공시 안 검색은 청크를 길게(표의 금액 행이 잘리지 않게), 넓은 검색은 짧게 보여 준다
        out = {"results": [h.brief(700 if rcept_no else 400) for h in hits]}
        if rcept_no:
            later = self.corrections_after(str(rcept_no))
            if later:  # 목록 메타데이터(제목)만 쓴다. C·C-1 모두 같은 정보를 받는다
                out["later_corrections"] = later
                out["note"] = "이 공시는 나중에 정정됨. 금액은 마지막 정정 공시에서 찾아라."
        return out

    def corrections_after(self, rcept_no: str) -> list[str]:
        """같은 회사·같은 기본 제목의 원공시 뒤에 나온 정정 공시('접수번호 날짜 제목'), 다음 원공시 전까지."""
        if rcept_no not in self.by_rcept.index or "base_title" not in self.df:
            return []
        row = self.by_rcept.loc[rcept_no]
        if _truthy(row.get("is_correction")):
            return []
        g = self.df[(self.df["corp_name"] == row["corp_name"]) & (self.df["base_title"] == row["base_title"])
                    & ((self.df["rcept_dt"] > row["rcept_dt"]) |
                       ((self.df["rcept_dt"] == row["rcept_dt"]) & (self.df["rcept_no"] > rcept_no)))]
        out = []
        for r in g.itertuples():
            if not _truthy(r.is_correction):
                break
            out.append(f"{r.rcept_no} {self._fmt_date(r.rcept_dt)} {' '.join(str(r.report_nm).split())}")
        return out

    def classify_event(self, rcept_no: str | None = None, text: str | None = None,
                       rcept_nos: list | None = None, corp_name: str | None = None,
                       start_date: str | None = None, end_date: str | None = None, event_type: str | None = None,
                       max_batch: int = 30) -> dict:
        if corp_name:  # 회사·기간 일괄 분류: 원문이 있는 공시를 모두 분류해 이벤트만 돌려준다 (긴 접수번호 목록 생성을 피함)
            return self._classify_period(corp_name, start_date, end_date, event_type)
        if rcept_nos:  # 여러 건을 한 번에 (개수 세기·기간 비교에서 단계 수를 아끼려고)
            out = []
            for r in list(dict.fromkeys(str(x) for x in rcept_nos))[:max_batch]:
                one = self.classify_event(rcept_no=r)
                out.append({"rcept_no": r, **({"error": one["error"]} if "error" in one
                                              else {"label": one["label"], "prob": one["prob"]})})
            return {"classifier": self.classifier.name, "input": "rcept_nos", "results": out,
                    **({"truncated": True} if len(rcept_nos) > max_batch else {})}
        src = "text"
        if rcept_no:
            pred = self._predict_rcept(str(rcept_no))
            if pred is None:
                return {"error": f"원문 텍스트 없음: {rcept_no}"}
            label, prob = pred
            return {"label": label, "prob": round(float(prob), 3), "classifier": self.classifier.name,
                    "input": "rcept_no", "rcept_no": rcept_no}
        label, prob = self.classifier.predict(text or "")
        return {"label": label, "prob": round(float(prob), 3), "classifier": self.classifier.name, "input": src}

    def _predict_rcept(self, rcept_no: str) -> tuple[str, float] | None:
        """접수번호 하나 분류 (결과 캐시). 원문이 없으면 None."""
        cache = self.__dict__.setdefault("_pred_cache", {})
        if rcept_no in cache:
            return cache[rcept_no]
        body = self.text_lookup(rcept_no) if self.text_lookup else None
        if body is None:
            cache[rcept_no] = None
            return None
        if self.classifier.name == "title_rule" and rcept_no in self.by_rcept.index:
            body = str(self.by_rcept.at[rcept_no, "report_nm"]) + "\n" + body
        label, prob = self.classifier.predict(body)
        cache[rcept_no] = (label, float(prob))
        return cache[rcept_no]

    def _classify_period(self, corp_name: str, start_date: str | None, end_date: str | None,
                         event_type: str | None = None) -> dict:
        corp, cands = self.resolve_corp(corp_name)
        if corp is None:
            return {"error": f"회사를 찾지 못함: {corp_name}", "candidates": cands}
        want = None
        if event_type:
            want = _match_label(event_type)
            if want is None or want == OTHER:
                return {"error": f"알 수 없는 event_type: {event_type}", "allowed": EVENTS}
        b, e = _ymd(start_date), _ymd(end_date)
        m = (self.df["corp_name"] == corp) & (self.df["rcept_dt"] >= (b or "0")) & (self.df["rcept_dt"] <= (e or "9"))
        rows = self.df[m].drop_duplicates("rcept_no")
        events, corrections, n_cls, n_none = [], [], 0, 0
        for r in rows.itertuples():
            pred = self._predict_rcept(str(r.rcept_no))
            if pred is None:
                n_none += 1
                continue
            n_cls += 1
            if pred[0] != OTHER and (want is None or pred[0] == want):
                line = (f"{r.rcept_no} {self._fmt_date(r.rcept_dt)} {' '.join(str(r.report_nm).split())} "
                        f"{pred[0]} {pred[1]:.2f}")
                (corrections if _truthy(getattr(r, "is_correction", False)) else events).append(line)
        return {"corp_name": corp, "classifier": self.classifier.name, "input": "period",
                **({"event_type": want, "count": len(events)} if want else {}),
                "n_disclosures": int(len(rows)), "n_classified": n_cls, "n_no_text": n_none,
                "columns": "접수번호 날짜 제목 라벨 확률", "events": events, "corrections": corrections,
                "note": "events 는 원공시, corrections 는 앞선 공시의 정정(새 건이 아님). "
                        "원문이 없는 공시는 분류하지 못함(n_no_text). 기타로 분류된 공시는 뺌."}

    @staticmethod
    def calculator(expression: str) -> dict:
        try:
            v = safe_calc(expression)
        except (ValueError, SyntaxError, ZeroDivisionError) as e:
            return {"error": f"계산 실패: {e}"}
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        return {"expression": expression, "result": v}


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "y")


def _match_label(s: str) -> str | None:
    n = normalize_title(s)
    for lab in LABELS:
        if normalize_title(lab) == n:
            return lab
    for lab in LABELS:  # '유상증자', '전환사채', '자기주식취득', '공급계약' 같은 줄임말
        if n and n in normalize_title(lab):
            return lab
    return None


# ---------------------------------------------------------------- 도구 상자
ALL_TOOLS = ("search_disclosure", "classify_event", "list_disclosures", "calculator")


class Toolbox:
    # 도구별 결과 길이 상한(자). 목록은 반기 기준 공시가 100건을 넘는 회사가 있어 길게 둔다(12/3 실데이터 확인).
    MAX_CHARS = {"list_disclosures": 7000, "classify_event": 4000, "search_disclosure": 4000}

    def __init__(self, db: DisclosureDB, enabled=ALL_TOOLS, max_result_chars: int = 2500):
        unknown = set(enabled) - set(TOOL_SPECS)
        assert not unknown, unknown
        self.db = db
        self.enabled = tuple(enabled)
        self.max_result_chars = max_result_chars
        self.specs = {k: TOOL_SPECS[k] for k in self.enabled}
        if db.event_source is None and "list_disclosures" in self.specs:  # event_type 인자 숨김
            spec = json.loads(json.dumps(self.specs["list_disclosures"]))
            spec["parameters"].pop("event_type", None)
            self.specs["list_disclosures"] = spec

    def call(self, name: str, args: dict) -> dict:
        if name not in self.specs:
            return {"error": f"사용할 수 없는 도구: {name}"}
        try:
            return getattr(self.db, name)(**args)
        except Exception as e:  # 도구 내부 오류는 모델에게 돌려주고 로그에 남긴다
            return {"error": f"{type(e).__name__}: {e}"}

    def render(self, result: dict, tool: str | None = None) -> str:
        s = json.dumps(result, ensure_ascii=False)
        cap = self.MAX_CHARS.get(tool, self.max_result_chars)
        if len(s) <= cap:
            return s
        return s[:cap] + ' …(잘림)"'

    @staticmethod
    def rcepts_in(result) -> set[str]:
        return set(re.findall(r"\d{14}", json.dumps(result, ensure_ascii=False)))
