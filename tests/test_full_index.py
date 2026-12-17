import numpy as np

from dartqa.full_index import FullResources, SparseBM25Retriever, bm25_matrix, build_bm25, build_docs
from fake_corpus import corpus, resources, tokenizer  # noqa: F401


def _full(corpus, tokenizer, tmp_path):
    """가짜 코퍼스를 data_full 처럼 쓰고(원문 캐시는 corpus/raw/dart_cache 공유) 확대 색인을 만든다."""
    idx = corpus / "index"
    r1 = build_docs(corpus, corpus / "raw" / "dart_cache", idx / "full_index.sqlite", tokenizer, workers=1, batch=3)
    r2 = build_docs(corpus, corpus / "raw" / "dart_cache", idx / "full_index.sqlite", tokenizer, workers=1)
    info = build_bm25(idx / "full_index.sqlite", idx)
    return r1, r2, info


def test_bm25_matrix_matches_rank_bm25():
    from rank_bm25 import BM25Okapi
    docs = [["유상", "증자", "결정", "증자"], ["전환", "사채", "결정"], [], ["자기", "주식", "취득", "결정", "결정"]]
    W, vocab = bm25_matrix(docs)
    ref = BM25Okapi([d or ["<empty>"] for d in docs])
    for q in (["증자", "결정"], ["결정", "결정", "사채"], ["없는말"]):
        ids = [vocab[t] for t in q if t in vocab]
        ours = np.asarray(W[:, ids].sum(axis=1)).ravel() if ids else np.zeros(len(docs))
        assert np.allclose(ours, ref.get_scores(q), atol=1e-5)


def test_full_index_same_as_eval_bm25(corpus, tokenizer, resources, tmp_path):
    r1, r2, info = _full(corpus, tokenizer, tmp_path)
    assert r1["docs_added"] == 8 and r2["docs_added"] == 0          # 이어받기: 두 번째는 할 일 없음
    assert info["chunks"] == len(resources.chunks)
    sp = SparseBM25Retriever(corpus / "index", tokenizer)
    for q in ("전환사채 전환가액", "유상증자 결정 자금조달의 목적", "계약상대방"):
        assert np.allclose(sp.scores(q), resources.bm25.scores(q), atol=1e-4)
        a = [h.chunk_id for h in sp.search(q, top_k=4)]
        b = [h.chunk_id for h in resources.bm25.search(q, top_k=4)]
        assert a == b
    hits = sp.search("유상증자 결정", top_k=10, corp_name="(주)가나바이오", start_date="2026-01-01")
    assert hits and {h.chunk["corp_name"] for h in hits} == {"가나바이오"}
    assert all(h.chunk["rcept_dt"] >= "20260101" for h in hits)
    assert {h.rcept_no for h in sp.search("금액", top_k=10, rcept_no="20261002000003")} == {"20261002000003"}


def test_full_resources_agent_tools(corpus, tokenizer, tmp_path):
    _full(corpus, tokenizer, tmp_path)
    res = FullResources(corpus, tokenizer=tokenizer)
    db = res.db()
    assert "가나바이오" in res.store.text("20260312000001") or "유상증자" in res.store.text("20260312000001")
    out = db.classify_event(corp_name="가나바이오", start_date="2026-01-01", end_date="2026-12-31", event_type="유상증자")
    assert out["count"] == 1 and out["corrections"]
    out = db.search_disclosure("권면총액", rcept_no="20261002000003")
    assert "30,000,000,000" in out["results"][0]["chunk"]
