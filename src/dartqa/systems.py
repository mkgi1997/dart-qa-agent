"""질의응답 시스템 A·B(단일 검색 RAG)와 C·C-1(도구 에이전트).

모든 시스템의 answer(question) 은 같은 모양의 dict 를 돌려준다 (run_qa.py 가 문항 단위로 저장):
  answer, evidence(rcept_no 목록), status, format_failures, format_log, steps/retrieved, sec, llm_calls
status: answered | format_fail | max_steps | error
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

from .protocol import clean_evidence, judge, tools_text
from .qa_build import COMMON_INSTRUCTIONS  # 평가셋과 같은 답변 규칙을 A·B·C·C-1 모두에 똑같이 넣는다
from .tools import Toolbox

TODAY = "2026-12-01"

RAG_SYSTEM = """너는 한국 기업 공시(DART) 질의응답 도우미다. 아래 [검색 결과]에 있는 공시 발췌만 근거로 답한다.

규칙:
1. 반드시 JSON 객체 하나만 출력한다. 설명 문장, 코드 블록 표시(```)를 붙이지 않는다.
2. 형식: {{"final_answer": "답", "evidence": ["근거 접수번호", ...]}}
3. evidence 에는 답의 근거가 된 검색 결과의 접수번호(14자리)만 넣는다.
4. 검색 결과로 답할 수 없으면 final_answer 를 "확인할 수 없음"으로 하고 evidence 는 빈 목록으로 둔다.
5. 오늘 날짜는 {today}이다.

{common}"""

AGENT_SYSTEM = """너는 한국 기업 공시(DART) 질의응답 에이전트다. 아래 도구를 쓸 수 있다.
{tools}

규칙:
1. 반드시 JSON 객체 하나만 출력한다. 설명 문장, 코드 블록 표시(```)를 붙이지 않는다.
2. 도구가 필요하면: {{"tool": "도구이름", "arguments": {{...}}}}
3. 답할 준비가 되면: {{"final_answer": "답", "evidence": ["접수번호", ...]}}
4. evidence 에는 도구 결과에서 본 접수번호(14자리)만 넣는다. 도구 결과로 답할 수 없으면 "확인할 수 없음"으로 답한다.
5. 날짜는 YYYY-MM-DD 형식으로 쓴다. 숫자 계산은 직접 하지 말고 calculator를 쓴다.
6. 오늘 날짜는 {today}이다.

{strategy}

{common}"""

# 질문 유형별 도구 사용 순서 안내. C 와 C-1 은 classify_event 유무만 다르게 쓴다(나머지 문장은 같음).
STRATEGY_WITH_CLASSIFIER = """도구 사용 순서:
- 건수·기간 비교·첫 공시 날짜: classify_event 에 corp_name, start_date, end_date, event_type(질문의 이벤트)을 주면 그 기간 공시 본문을 분류기로 읽어 그 이벤트 원공시(events)와 건수(count)를 돌려준다. 건수는 count 를 그대로 쓴다. corrections(정정)는 세지 않는다. 접수번호 목록을 길게 쓰지 마라.
- 제목이 [기재정정]·[발행조건확정] 처럼 대괄호 표시로 시작하는 공시는 앞선 공시의 정정이므로 새 건으로 세지 않는다. 원공시가 질문 기간 밖이면 그 건은 기간에 넣지 않는다.
- 기간 비교: 두 기간을 각각 따로 조회해 기간별 건수를 센다. 질문의 이벤트가 아닌 공시는 세지 않는다. 답은 건수가 더 큰 기간 이름을 맨 앞에 쓰고 괄호에 두 기간 건수를 적는다(예: 2026년 3분기 (2026년 2분기 0건, 2026년 3분기 2건)). 두 건수가 같을 때만 '같음'으로 시작한다.
- 금액·합계: 위 방법으로 해당 공시를 고른 뒤 search_disclosure 에 rcept_no 와 금액 항목 이름(예: 권면총액, 자금조달의 목적, 취득예정금액)을 주어 공시마다 금액을 찾는다. 결과에 later_corrections(나중 정정 공시)가 있으면 그 마지막 접수번호로 다시 search_disclosure 해서 그 금액을 쓴다. 여러 건이면 calculator 로 더한다."""
STRATEGY_NO_CLASSIFIER = """도구 사용 순서:
- 건수·기간 비교·첫 공시 날짜: list_disclosures 로 회사·기간 공시 목록을 받고, 해당 이벤트 공시만 센다.
- 제목이 [기재정정]·[발행조건확정] 처럼 대괄호 표시로 시작하는 공시는 앞선 공시의 정정이므로 새 건으로 세지 않는다. 원공시가 질문 기간 밖이면 그 건은 기간에 넣지 않는다.
- 기간 비교: 두 기간을 각각 따로 조회해 기간별 건수를 센다. 질문의 이벤트가 아닌 공시는 세지 않는다. 답은 건수가 더 큰 기간 이름을 맨 앞에 쓰고 괄호에 두 기간 건수를 적는다(예: 2026년 3분기 (2026년 2분기 0건, 2026년 3분기 2건)). 두 건수가 같을 때만 '같음'으로 시작한다.
- 금액·합계: 위 방법으로 해당 공시를 고른 뒤 search_disclosure 에 rcept_no 와 금액 항목 이름(예: 권면총액, 자금조달의 목적, 취득예정금액)을 주어 공시마다 금액을 찾는다. 결과에 later_corrections(나중 정정 공시)가 있으면 그 마지막 접수번호로 다시 search_disclosure 해서 그 금액을 쓴다. 여러 건이면 calculator 로 더한다."""

TOOL_RESULT_MSG = "도구 결과: {result}\n다음 행동을 JSON 하나로 출력하라."
FORMAT_RETRY_MSG = ("형식 오류({category}: {detail}). 설명 없이 JSON 객체 하나만 다시 출력하라. "
                    '도구 호출은 {{"tool": ..., "arguments": {{...}}}}, 답은 {{"final_answer": ..., "evidence": [...]}}.')
FORCE_FINAL_MSG = "더 이상 도구를 쓸 수 없다. 지금까지의 도구 결과만으로 final_answer JSON 하나를 출력하라."


def _date(d: str) -> str:
    d = str(d or "")
    return f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 else d


# ================================================================ A·B: 단일 검색 RAG
@dataclass
class RAGConfig:
    top_k: int = 5
    max_context_chars: int = 4000    # 상위 k 청크 합계 상한 (T4 메모리·속도)
    max_new_tokens: int = 256
    format_retries: int = 0          # RAG는 기본적으로 재시도하지 않는다 (한 번 생성이 단일 검색 RAG의 정의)
    today: str = TODAY


class RAGSystem:
    def __init__(self, name: str, retriever, llm, cfg: RAGConfig = RAGConfig()):
        self.name, self.retriever, self.llm, self.cfg = name, retriever, llm, cfg

    def config(self) -> dict:
        return {"system": self.name, "retriever": getattr(self.retriever, "name", type(self.retriever).__name__),
                "model": getattr(self.llm, "model_id", "?"), **asdict(self.cfg)}

    def build_context(self, hits) -> str:
        blocks, used = [], 0
        for h in hits:
            c = h.chunk
            head = f"[{h.rank}] 접수번호 {h.rcept_no} | {c.get('corp_name')} | {_date(c.get('rcept_dt'))} | {c.get('report_nm')}"
            body = c["text"]
            room = self.cfg.max_context_chars - used - len(head) - 1
            if room <= 50:
                break
            body = body[:room]
            blocks.append(head + "\n" + body)
            used += len(head) + len(body) + 2
        return "\n\n".join(blocks)

    def answer(self, question: str) -> dict:
        t0 = time.time()
        hits = self.retriever.search(question, top_k=self.cfg.top_k)
        ctx = self.build_context(hits)
        msgs = [{"role": "system", "content": RAG_SYSTEM.format(today=self.cfg.today, common=COMMON_INSTRUCTIONS)},
                {"role": "user", "content": f"[검색 결과]\n{ctx}\n\n[질문]\n{question}"}]
        fmt_log, out, j = [], "", None
        for attempt in range(self.cfg.format_retries + 1):
            out = self.llm.chat(msgs, max_new_tokens=self.cfg.max_new_tokens)
            j = judge(out, allow_tools=False)
            fmt_log.append({"step": 1, "attempt": attempt, "category": j["category"], "detail": j["detail"], "raw": out})
            if j["action"] == "final_answer":
                break
            msgs += [{"role": "assistant", "content": out},
                     {"role": "user", "content": FORMAT_RETRY_MSG.format(category=j["category"], detail=j["detail"])}]
        retrieved = [{"rank": h.rank, "rcept_no": h.rcept_no, "chunk_id": h.chunk_id, "score": round(h.score, 4)}
                     for h in hits]
        seen = {h.rcept_no for h in hits}
        if j and j["action"] == "final_answer":
            ev = clean_evidence(j["obj"].get("evidence"))
            ans, status = j["obj"]["final_answer"], "answered"
        else:
            ev, ans, status = [], "", "format_fail"
        return {"answer": ans, "evidence": ev, "status": status,
                "evidence_unseen": [e for e in ev if e not in seen],
                "format_failures": sum(f["category"] not in ("ok", "ok_wrapped") for f in fmt_log),
                "format_log": fmt_log, "retrieved": retrieved, "llm_calls": len(fmt_log),
                "sec": round(time.time() - t0, 2)}


# ================================================================ C·C-1: 도구 에이전트
@dataclass
class AgentConfig:
    max_steps: int = 6               # 도구 호출 + 최종 답 생성 단계 상한
    format_retries: int = 1          # 한 단계에서 형식 오류 시 다시 요청하는 횟수
    max_new_tokens: int = 384           # 256 에서 접수번호 목록이 잘린 적 있음(12/3)
    force_final: bool = True         # 단계 상한에 닿으면 도구 없이 최종 답을 한 번 더 요청
    today: str = TODAY


class AgentSystem:
    def __init__(self, name: str, toolbox: Toolbox, llm, cfg: AgentConfig = AgentConfig()):
        self.name, self.toolbox, self.llm, self.cfg = name, toolbox, llm, cfg
        strategy = STRATEGY_WITH_CLASSIFIER if "classify_event" in toolbox.specs else STRATEGY_NO_CLASSIFIER
        self.system_prompt = AGENT_SYSTEM.format(tools=tools_text(toolbox.specs), today=cfg.today, strategy=strategy,
                                                 common=COMMON_INSTRUCTIONS)

    def config(self) -> dict:
        return {"system": self.name, "tools": list(self.toolbox.enabled), "model": getattr(self.llm, "model_id", "?"),
                "classifier": self.toolbox.db.classifier.name, "event_source": self.toolbox.db.event_source,
                **asdict(self.cfg)}

    def _step(self, msgs, step, fmt_log, allow_tools=True):
        """형식 재시도를 포함한 한 단계. (judge 결과, 원출력) — 끝까지 실패하면 action=None."""
        j, out = None, ""
        for attempt in range(self.cfg.format_retries + 1):
            out = self.llm.chat(msgs, max_new_tokens=self.cfg.max_new_tokens)
            j = judge(out, specs=self.toolbox.specs, allow_tools=allow_tools)
            fmt_log.append({"step": step, "attempt": attempt, "category": j["category"], "detail": j["detail"],
                            "raw": out, "sec": getattr(self.llm, "last", {}).get("sec")})
            if j["action"] is not None:
                return j, out
            msgs += [{"role": "assistant", "content": out},
                     {"role": "user", "content": FORMAT_RETRY_MSG.format(category=j["category"], detail=j["detail"])}]
        return j, out

    def answer(self, question: str) -> dict:
        t0 = time.time()
        msgs = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": question}]
        fmt_log, tool_calls, seen = [], [], set()
        status, final = "max_steps", None
        for step in range(1, self.cfg.max_steps + 1):
            j, out = self._step(msgs, step, fmt_log)
            if j["action"] is None:
                status = "format_fail"
                break
            if j["action"] == "final_answer":
                final, status = j["obj"], "answered"
                break
            name, args = j["obj"]["tool"], j["obj"].get("arguments", {})
            ts = time.time()
            result = self.toolbox.call(name, args)
            rendered = self.toolbox.render(result, name)
            seen |= Toolbox.rcepts_in(rendered)
            tool_calls.append({"step": step, "tool": name, "arguments": args, "error": result.get("error"),
                               "result": rendered, "sec": round(time.time() - ts, 3)})
            msgs += [{"role": "assistant", "content": out},
                     {"role": "user", "content": TOOL_RESULT_MSG.format(result=rendered)}]
        if status == "max_steps" and self.cfg.force_final:
            msgs.append({"role": "user", "content": FORCE_FINAL_MSG})
            j, _ = self._step(msgs, self.cfg.max_steps + 1, fmt_log, allow_tools=False)
            if j["action"] == "final_answer":
                final, status = j["obj"], "answered_forced"
            else:
                status = "format_fail"
        ev = clean_evidence(final.get("evidence")) if final else []
        return {"answer": final["final_answer"] if final else "", "evidence": ev, "status": status,
                "evidence_unseen": [e for e in ev if e not in seen],
                "format_failures": sum(f["category"] not in ("ok", "ok_wrapped") for f in fmt_log),
                "format_log": fmt_log, "tool_calls": tool_calls, "n_tool_calls": len(tool_calls),
                "tools_used": sorted({t["tool"] for t in tool_calls}), "llm_calls": len(fmt_log),
                "sec": round(time.time() - t0, 2)}


SYSTEM_NAMES = ("A", "B", "C", "C-1")


def make_system(name: str, *, llm, bm25=None, hybrid=None, db=None,
                rag_cfg: RAGConfig = RAGConfig(), agent_cfg: AgentConfig = AgentConfig()):
    """A: BM25 RAG, B: 하이브리드 RAG, C: 에이전트(도구 4개), C-1: classify_event 제외."""
    from .tools import ALL_TOOLS
    if name == "A":
        return RAGSystem("A", bm25, llm, rag_cfg)
    if name == "B":
        return RAGSystem("B", hybrid, llm, rag_cfg)
    if name == "C":
        return AgentSystem("C", Toolbox(db, ALL_TOOLS), llm, agent_cfg)
    if name == "C-1":
        return AgentSystem("C-1", Toolbox(db, [t for t in ALL_TOOLS if t != "classify_event"]), llm, agent_cfg)
    raise ValueError(f"알 수 없는 시스템: {name} (가능: {SYSTEM_NAMES})")
