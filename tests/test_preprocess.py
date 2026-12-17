import json

from dartqa.preprocess import ChunkConfig, DocProcessor, chunk_text, chunk_stats
from fake_corpus import corpus, resources, tokenizer  # noqa: F401


def test_chunk_text_keeps_lines_and_limit():
    text = "\n".join(f"{i}. 항목 | 값 {i * 1000:,}원" for i in range(100))
    chunks = chunk_text(text, max_chars=200, overlap_lines=1)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    lines = set(text.splitlines())
    assert all(l in lines for c in chunks for l in c.splitlines())  # 표 행이 중간에서 잘리지 않음
    assert chunks[1].splitlines()[0] == chunks[0].splitlines()[-1]  # 겹침 1줄


def test_chunk_text_splits_overlong_line():
    chunks = chunk_text("가" * 1500, max_chars=700)
    assert [len(c) for c in chunks] == [700, 700, 100]


def test_tokenizer_content_words(tokenizer):
    toks = tokenizer("운영자금 5,000,000,000원 규모의 유상증자를 결정했다")
    assert "유상" in toks and "증자" in toks and "5000000000" in toks
    assert "를" not in toks and "의" not in toks


def test_doc_processor_cache(corpus, tokenizer):
    proc = DocProcessor(corpus, tokenizer, ChunkConfig(max_chars=300))
    meta = {"rcept_no": "20261002000003", "corp_name": "가나바이오", "rcept_dt": "20261002",
            "report_nm": "주요사항보고서(전환사채권발행결정)", "label": "전환사채권발행결정"}
    zp = "document/rcept_no=20261002000003.zip"
    ch = proc.doc_chunks(meta, zp)
    assert ch and ch[0]["chunk_id"] == "20261002000003_000"
    assert "전환가액 | 12,500원" in proc.cached_text("20261002000003")  # 표는 행 단위
    (corpus / "raw" / "dart_cache" / zp).unlink()   # 캐시가 있으면 ZIP 없이도 된다
    assert proc.doc_chunks(meta, zp) == ch
    proc2 = DocProcessor(corpus, tokenizer, ChunkConfig(max_chars=200))  # 설정이 바뀌면 다시 만들되 텍스트 캐시는 재사용
    assert proc2.doc_chunks(meta, zp)[0]["text"]


def test_build_chunks_all_docs(resources):
    docs = {c["rcept_no"] for c in resources.chunks}
    assert len(docs) == 8 and "20250210000009" not in docs   # missing 원문 제외
    long_doc = [c for c in resources.chunks if c["rcept_no"] == "20260715000008"]
    assert len(long_doc) > 1
    c = resources.chunks[0]
    assert {"chunk_id", "rcept_no", "corp_name", "rcept_dt", "report_nm", "label", "text", "tokens", "header"} <= set(c)
    assert (resources.data / "interim" / "chunks.jsonl").exists()
    json.dumps(resources.chunks, ensure_ascii=False)
    assert "chars" in chunk_stats(resources.chunks).columns
