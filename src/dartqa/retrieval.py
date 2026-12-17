"""검색기: A = BM25(Kiwi 토큰 + rank-bm25), B = BM25 + 임베딩(google/embeddinggemma-300m)을 RRF로 결합.

세 검색기 모두 같은 search(query, top_k, corp_name=, start_date=, end_date=) 인터페이스를 쓴다.
필터(회사·기간)는 에이전트의 search_disclosure 도구가 쓰고, 단일 검색 RAG(A·B)는 필터 없이 질문만으로 검색한다.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .preprocess import KiwiTokenizer

log = logging.getLogger(__name__)

EMBED_MODEL_ID = "google/embeddinggemma-300m"


@dataclass
class Hit:
    chunk_id: str
    rcept_no: str
    score: float
    rank: int
    chunk: dict = field(repr=False)

    def brief(self, max_chars: int = 400) -> dict:
        c = self.chunk
        d = str(c.get("rcept_dt", ""))
        return {"rcept_no": self.rcept_no, "date": f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 else d,
                "corp_name": c.get("corp_name"), "title": c.get("report_nm"),
                "chunk": c["text"][:max_chars], "score": round(float(self.score), 4)}


def norm_corp(name: str | None) -> str:
    """'(주)가나다', '주식회사 가나다', '가나다 ' → '가나다'"""
    s = re.sub(r"\(주\)|㈜|주식회사|\s+", "", str(name or ""))
    return s.lower()


def _ymd(s: str | None) -> str | None:
    """'2026-03-01' / '20260301' → '20260301'"""
    if not s:
        return None
    d = re.sub(r"\D", "", str(s))
    return d if len(d) == 8 else None


class ChunkFilter:
    """청크 메타데이터로 회사·기간 마스크를 만든다."""

    def __init__(self, chunks: list[dict]):
        self.corp = np.array([norm_corp(c.get("corp_name")) for c in chunks])
        self.date = np.array([str(c.get("rcept_dt") or "") for c in chunks])
        self.rcept = np.array([str(c.get("rcept_no") or "") for c in chunks])

    def mask(self, corp_name=None, start_date=None, end_date=None, rcept_no=None) -> np.ndarray | None:
        m = None
        if rcept_no:  # 한 공시 안에서만 찾기 (에이전트가 금액 등 세부 항목을 찾을 때)
            m = self.rcept == str(rcept_no)
        if corp_name and m is None:
            m = self.corp == norm_corp(corp_name)
        b, e = _ymd(start_date), _ymd(end_date)
        if b or e:
            dm = np.ones(len(self.date), bool)
            if b:
                dm &= self.date >= b
            if e:
                dm &= self.date <= e
            m = dm if m is None else (m & dm)
        return m


def _top(scores: np.ndarray, k: int, mask: np.ndarray | None) -> list[int]:
    s = scores.astype(float).copy()
    if mask is not None:
        s[~mask] = -np.inf
    k = min(k, int(np.isfinite(s).sum()))
    if k <= 0:
        return []
    idx = np.argpartition(-s, k - 1)[:k]
    return [int(i) for i in idx[np.argsort(-s[idx], kind="stable")]]


class Retriever(Protocol):
    def search(self, query: str, top_k: int = 5, **filters) -> list[Hit]: ...


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[dict], tokenizer: KiwiTokenizer | None = None, k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.tok = tokenizer or KiwiTokenizer()
        corpus = [c["tokens"] if c.get("tokens") else ["<empty>"] for c in chunks]
        self.bm25 = BM25Okapi(corpus, k1=k1, b=b)
        self.filter = ChunkFilter(chunks)

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(self.tok(query)))

    def search(self, query: str, top_k: int = 5, **filters) -> list[Hit]:
        s = self.scores(query)
        idx = _top(s, top_k, self.filter.mask(**filters))
        return [Hit(self.chunks[i]["chunk_id"], self.chunks[i]["rcept_no"], float(s[i]), r + 1, self.chunks[i])
                for r, i in enumerate(idx)]


# ---------------------------------------------------------------- 임베딩
class Embedder(Protocol):
    model_id: str
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...
    def encode_documents(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """google/embeddinggemma-300m (sentence-transformers). 질의·문서에 모델 권장 프롬프트를 붙인다.

    embeddinggemma는 float16 활성값을 지원하지 않는다(모델 카드). T4는 bfloat16이 없으므로 float32로 돌린다(300M이라 충분).
    """

    def __init__(self, model_id: str = EMBED_MODEL_ID, device: str | None = None, batch_size: int = 32,
                 max_seq_length: int = 512):
        from sentence_transformers import SentenceTransformer
        self.model_id = model_id
        self.model = SentenceTransformer(model_id, device=device)  # 기본 float32 로드 (half() 하지 않는다)
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size

    def _enc(self, texts, kind):
        fn = getattr(self.model, f"encode_{kind}", None)
        kw = dict(batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True,
                  show_progress_bar=len(texts) > 1000)
        if fn is not None:
            return fn(texts, **kw)
        return self.model.encode(texts, prompt_name=kind, **kw)

    def encode_queries(self, texts):
        return self._enc(texts, "query")

    def encode_documents(self, texts):
        return self._enc(texts, "document")


def doc_text_for_embedding(c: dict) -> str:
    return f"{c.get('header', '')}\n{c['text']}"


class DenseRetriever:
    name = "dense"

    def __init__(self, chunks: list[dict], embedder: Embedder, cache_path: str | Path | None = None):
        self.chunks = chunks
        self.embedder = embedder
        self.filter = ChunkFilter(chunks)
        self.emb = self._load_or_encode(Path(cache_path) if cache_path else None)

    def _load_or_encode(self, cache: Path | None) -> np.ndarray:
        ids = [c["chunk_id"] for c in self.chunks]
        if cache and cache.exists() and cache.with_suffix(".ids.json").exists():
            meta = json.loads(cache.with_suffix(".ids.json").read_text(encoding="utf-8"))
            if meta.get("ids") == ids and meta.get("model_id") == self.embedder.model_id:
                log.info("임베딩 캐시 사용: %s", cache)
                return np.load(cache)
        emb = np.asarray(self.embedder.encode_documents([doc_text_for_embedding(c) for c in self.chunks]), dtype=np.float32)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, emb)
            cache.with_suffix(".ids.json").write_text(
                json.dumps({"model_id": self.embedder.model_id, "ids": ids}, ensure_ascii=False), encoding="utf-8")
        return emb

    def scores(self, query: str) -> np.ndarray:
        q = np.asarray(self.embedder.encode_queries([query]), dtype=np.float32)[0]
        return self.emb @ q

    def search(self, query: str, top_k: int = 5, **filters) -> list[Hit]:
        s = self.scores(query)
        idx = _top(s, top_k, self.filter.mask(**filters))
        return [Hit(self.chunks[i]["chunk_id"], self.chunks[i]["rcept_no"], float(s[i]), r + 1, self.chunks[i])
                for r, i in enumerate(idx)]


class HybridRetriever:
    """BM25와 임베딩 각각 상위 candidate_k 를 Reciprocal Rank Fusion(k=60)으로 합친다.

    점수 척도가 다른 두 검색기를 가중치 조정 없이 합칠 수 있어 개발셋이 작은 이 과제에 맞다.
    """
    name = "hybrid"

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, candidate_k: int = 50, rrf_k: int = 60):
        assert [c["chunk_id"] for c in bm25.chunks] == [c["chunk_id"] for c in dense.chunks]
        self.bm25, self.dense = bm25, dense
        self.chunks = bm25.chunks
        self.candidate_k, self.rrf_k = candidate_k, rrf_k

    def search(self, query: str, top_k: int = 5, **filters) -> list[Hit]:
        fused: dict[int, float] = {}
        mask = self.bm25.filter.mask(**filters)
        for s in (self.bm25.scores(query), self.dense.scores(query)):
            for r, i in enumerate(_top(s, self.candidate_k, mask)):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + r + 1)
        order = sorted(fused, key=lambda i: (-fused[i], i))[:top_k]
        return [Hit(self.chunks[i]["chunk_id"], self.chunks[i]["rcept_no"], fused[i], r + 1, self.chunks[i])
                for r, i in enumerate(order)]
