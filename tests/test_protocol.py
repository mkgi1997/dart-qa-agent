from dartqa.protocol import clean_evidence, judge


def test_judge_categories():
    cases = [
        ('{"tool": "calculator", "arguments": {"expression": "1+2"}}', "ok"),
        ('```json\n{"final_answer": "2회", "evidence": ["20260315000123"]}\n```', "ok_wrapped"),
        ("답은 2회입니다.", "no_json"),
        ('{"tool": "calculator", "arguments": {"expression": "1+2"', "invalid_json"),
        ('{"tool": "search", "arguments": {}}', "unknown_tool"),
        ('{"tool": "list_disclosures", "arguments": {"corp_name": "A", "start_date": "2026.01.01", "end_date": "2026-12-31"}}', "bad_arg"),
        ('{"tool": "list_disclosures", "arguments": {"corp_name": "A"}}', "missing_arg"),
        ('{"tool": "classify_event", "arguments": {}}', "missing_arg"),
        ('{"tool": "classify_event", "arguments": {"rcept_no": "20260312000001"}}', "ok"),
        ('{"tool": "classify_event", "arguments": {"rcept_no": "2026"}}', "bad_arg"),
        ('{"answer": "x"}', "bad_schema"),
        ('{"final_answer": "a \\"b\\" {c}", "evidence": []}', "ok"),
    ]
    for text, want in cases:
        assert judge(text)["category"] == want, text


def test_rag_mode_rejects_tool_call():
    assert judge('{"tool": "calculator", "arguments": {"expression": "1"}}', allow_tools=False)["category"] == "bad_schema"


def test_clean_evidence():
    assert clean_evidence(["20260312000001", "접수번호 20260312000001", "rcept 20261002000003", "x"]) == [
        "20260312000001", "20261002000003"]
