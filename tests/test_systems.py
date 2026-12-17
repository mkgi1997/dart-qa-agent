import json

from dartqa.llm import ScriptedLLM
from dartqa.run_qa import load_questions, load_results, run_questions, summarize_runs
from dartqa.systems import AgentConfig, RAGConfig
from fake_corpus import corpus, resources, tokenizer  # noqa: F401

FA = lambda a, ev: json.dumps({"final_answer": a, "evidence": ev}, ensure_ascii=False)  # noqa: E731
TOOL = lambda n, **a: json.dumps({"tool": n, "arguments": a}, ensure_ascii=False)    # noqa: E731


# ---------------------------------------------------------------- A·B RAG
def test_rag_answer_and_context(resources):
    llm = ScriptedLLM([FA("12,500원", ["20261002000003", "20990101000000"])])
    sysA = resources.system("A", llm, rag_cfg=RAGConfig(top_k=3, max_context_chars=1500))
    r = sysA.answer("가나바이오 전환사채의 전환가액은?")
    assert r["status"] == "answered" and r["answer"] == "12,500원"
    assert r["retrieved"][0]["rcept_no"] == "20261002000003"
    assert r["evidence_unseen"] == ["20990101000000"]          # 검색 결과에 없던 접수번호 = 근거 환각
    user = llm.calls[0][1]["content"]
    assert "접수번호 20261002000003" in user and len(user) < 1500 + 200
    from dartqa.qa_build import COMMON_INSTRUCTIONS
    assert COMMON_INSTRUCTIONS in llm.calls[0][0]["content"]


def test_rag_format_fail_recorded(resources):
    sysB = resources.system("B", ScriptedLLM(["전환가액은 12,500원입니다."]))
    r = sysB.answer("전환가액?")
    assert r["status"] == "format_fail" and r["format_failures"] == 1 and r["format_log"][0]["category"] == "no_json"
    assert sysB.config()["retriever"] == "hybrid"


# ---------------------------------------------------------------- C·C-1 에이전트
def test_agent_multi_step(resources):
    llm = ScriptedLLM([
        TOOL("list_disclosures", corp_name="가나바이오", start_date="2026-01-01", end_date="2026-12-31"),
        TOOL("classify_event", rcept_no="20261002000003"),
        FA("1회", ["20260312000001"]),
    ])
    sysC = resources.system("C", llm)
    r = sysC.answer("가나바이오가 2026년에 유상증자 결정을 몇 번 공시했어?")
    assert r["status"] == "answered" and r["answer"] == "1회" and r["evidence"] == ["20260312000001"]
    assert [t["tool"] for t in r["tool_calls"]] == ["list_disclosures", "classify_event"]
    assert '"count": 3' in r["tool_calls"][0]["result"]                     # 필터 없음: 2026년 공시 전부
    assert '"label": "전환사채권발행결정"' in r["tool_calls"][1]["result"]
    assert r["evidence_unseen"] == [] and r["format_failures"] == 0 and r["llm_calls"] == 3
    assert "classify_event" in llm.calls[0][0]["content"]                     # 시스템 프롬프트에 도구 목록
    from dartqa.qa_build import COMMON_INSTRUCTIONS
    assert COMMON_INSTRUCTIONS in llm.calls[0][0]["content"]
    assert llm.calls[1][-1]["content"].startswith("도구 결과:")


def test_agent_format_retry_then_success(resources):
    llm = ScriptedLLM(["먼저 목록을 보겠습니다.", "```json\n" + FA("확인할 수 없음", []) + "\n```"])
    r = resources.system("C", llm).answer("질문")
    assert r["status"] == "answered"
    assert [f["category"] for f in r["format_log"]] == ["no_json", "ok_wrapped"]
    assert r["format_failures"] == 1
    assert "형식 오류(no_json" in llm.calls[1][-1]["content"]


def test_agent_format_fail_gives_up(resources):
    r = resources.system("C", ScriptedLLM(["몰라", "몰라"]), agent_cfg=AgentConfig(format_retries=1)).answer("질문")
    assert r["status"] == "format_fail" and r["answer"] == "" and r["format_failures"] == 2


def test_c1_has_no_classifier(resources):
    llm = ScriptedLLM([TOOL("classify_event", rcept_no="20261002000003"), FA("기타", [])])
    r = resources.system("C-1", llm).answer("20261002000003 공시는 무슨 이벤트야?")
    assert r["format_log"][0]["category"] == "unknown_tool"     # C-1 에는 없는 도구 → 형식 실패로 기록
    assert "classify_event" not in llm.calls[0][0]["content"]
    assert "event_type" not in llm.calls[0][0]["content"]                   # 필터 인자도 프롬프트에 없음
    bad = resources.system("C-1", ScriptedLLM([TOOL("list_disclosures", corp_name="가나바이오", start_date="2026-01-01",
                                                    end_date="2026-12-31", event_type="유상증자"), FA("x", [])])).answer("?")
    assert bad["format_log"][0]["category"] == "bad_arg"
    rc = resources.system("C", ScriptedLLM([TOOL("classify_event", rcept_no="20261002000003"), FA("전환사채권발행결정", ["20261002000003"])])).answer("?")
    assert '"label": "전환사채권발행결정"' in rc["tool_calls"][0]["result"]


def test_agent_max_steps_forces_final(resources):
    loop = TOOL("search_disclosure", query="유상증자")
    llm = ScriptedLLM([loop, loop, FA("2회", ["20260312000001"])])
    r = resources.system("C", llm, agent_cfg=AgentConfig(max_steps=2)).answer("?")
    assert r["status"] == "answered_forced" and r["n_tool_calls"] == 2
    assert "더 이상 도구를 쓸 수 없다" in llm.calls[-1][-1]["content"]


def test_tool_error_is_returned_to_model(resources):
    llm = ScriptedLLM([TOOL("list_disclosures", corp_name="없는회사", start_date="2026-01-01", end_date="2026-12-31"),
                       FA("확인할 수 없음", [])])
    r = resources.system("C", llm).answer("?")
    assert r["tool_calls"][0]["error"].startswith("회사를 찾지 못함")


# ---------------------------------------------------------------- 문항 단위 저장·이어서 실행
def test_run_questions_resume(resources, tmp_path):
    qpath = tmp_path / "q.jsonl"
    qpath.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [
        {"id": "d01", "question": "전환가액?", "answer": "12,500원", "split": "dev"},
        {"id": "d02", "question": "계약상대방?", "answer": "오메가전자", "split": "dev", "answer_format": "'N건'"},
        {"id": "t01", "question": "x", "split": "test"},
    ]), encoding="utf-8")
    qs = load_questions(qpath, split="dev")
    assert qs == [{"qid": "d01", "question": "전환가액?"}, {"qid": "d02", "question": "계약상대방?\n(답 형식: 'N건')"}]  # 정답 열 제외

    calls = {"n": 0}
    def flaky(messages):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("CUDA out of memory")
        return FA("답", [])
    out = tmp_path / "res" / "A.jsonl"
    sysA = resources.system("A", ScriptedLLM(flaky))
    recs = run_questions(sysA, qs, out, verbose=False)
    assert [r["status"] for r in recs] == ["answered", "error"]
    assert "CUDA" in recs[1]["error"]
    recs = run_questions(sysA, qs, out, verbose=False)            # 이어서: d01 건너뛰고 d02 재실행
    assert calls["n"] == 3 and [r["status"] for r in recs] == ["answered", "answered"]
    assert len(load_results(out)) == 2
    with open(out, "a", encoding="utf-8") as f:
        f.write('{"qid": "broken')                               # 쓰는 중 끊긴 줄은 무시
    assert len(load_results(out)) == 2
    s = summarize_runs(recs)
    assert s.loc[0, "answered"] == 2 and s.loc[0, "json_fail_rate_strict"] == 0.0
