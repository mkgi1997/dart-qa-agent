import numpy as np

from dartqa.retrieval import DenseRetriever, HybridRetriever, norm_corp
from fake_corpus import HashEmbedder, corpus, resources, tokenizer  # noqa: F401


def test_bm25_finds_relevant_doc(resources):
    hits = resources.bm25.search("전환사채 전환가액", top_k=3)
    assert hits[0].rcept_no == "20261002000003"
    assert [h.rank for h in hits] == [1, 2, 3]


def test_bm25_filters(resources):
    hits = resources.bm25.search("유상증자 결정", top_k=10, corp_name="(주)가나바이오")
    assert hits and {h.chunk["corp_name"] for h in hits} == {"가나바이오"}
    hits = resources.bm25.search("유상증자 결정", top_k=10, start_date="2026-07-01", end_date="2026-12-31")
    assert hits and all("20260701" <= h.chunk["rcept_dt"] <= "20261231" for h in hits)
    assert resources.bm25.search("유상증자", corp_name="없는회사") == []


def test_norm_corp():
    assert norm_corp("(주)가나 바이오") == norm_corp("주식회사 가나바이오") == "가나바이오"


def test_hybrid_rrf_and_embedding_cache(resources, tmp_path):
    emb = HashEmbedder()
    cache = tmp_path / "emb.npy"
    d1 = DenseRetriever(resources.chunks, emb, cache)
    n_calls = emb.calls
    d2 = DenseRetriever(resources.chunks, emb, cache)
    assert emb.calls == n_calls and np.allclose(d1.emb, d2.emb)   # 캐시 재사용
    hyb = HybridRetriever(resources.bm25, d2)
    hits = hyb.search("자기주식 취득 목적", top_k=3)
    assert hits[0].rcept_no == "20260110000005"
    assert hits[0].score <= 2 / 61 + 1e-9


def test_resources_hybrid_property(resources):
    hits = resources.hybrid.search("계약상대방", top_k=2, corp_name="삼성전자")
    assert hits[0].rcept_no == "20250515000004"
    assert (resources.data / "index" / "emb_hash-embedder.npy").exists()
