"""데이터 폴더에서 검색기·도구 DB·시스템을 한 번에 만든다 (스크립트·노트북 공용).

필요 파일: DATA/interim/disclosures.csv, DATA/interim/doc_manifest.csv (+ 원문 ZIP)
산출 캐시: DATA/interim/chunks.jsonl, DATA/interim/doc_text/, DATA/interim/doc_chunks/, DATA/index/emb_*.npy
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .config import data_dir
from .preprocess import ChunkConfig, DocProcessor, KiwiTokenizer, build_chunks, read_jsonl
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from .tools import DisclosureDB

log = logging.getLogger(__name__)


def load_chunks(data: Path, rebuild: bool = False, cfg: ChunkConfig = ChunkConfig(),
                tokenizer: KiwiTokenizer | None = None) -> list[dict]:
    path = data / "interim" / "chunks.jsonl"
    if path.exists() and not rebuild:
        return read_jsonl(path)
    disc = pd.read_csv(data / "interim" / "disclosures.csv", dtype=str)
    manifest = pd.read_csv(data / "interim" / "doc_manifest.csv", dtype=str)
    return build_chunks(data, manifest, disc, DocProcessor(data, tokenizer, cfg), path)


class Resources:
    """검색기와 DB를 필요할 때 만든다. 임베딩(B)은 system B를 쓸 때만 로드한다."""

    def __init__(self, data_dir_override=None, embedder=None, classifier=None, event_source: str | None = None,
                 tokenizer: KiwiTokenizer | None = None, rebuild_chunks: bool = False):
        self.data = data_dir(data_dir_override)
        self.tok = tokenizer or KiwiTokenizer()
        self.chunks = load_chunks(self.data, rebuild_chunks, tokenizer=self.tok)
        self.proc = DocProcessor(self.data, self.tok)
        self._embedder = embedder
        self._bm25 = self._hybrid = None
        self.classifier = classifier
        self.event_source = event_source
        self.disclosures = pd.read_csv(self.data / "interim" / "disclosures.csv", dtype=str)

    @property
    def bm25(self) -> BM25Retriever:
        if self._bm25 is None:
            self._bm25 = BM25Retriever(self.chunks, self.tok)
        return self._bm25

    @property
    def hybrid(self) -> HybridRetriever:
        if self._hybrid is None:
            if self._embedder is None:
                from .retrieval import SentenceTransformerEmbedder
                self._embedder = SentenceTransformerEmbedder()
            tag = self._embedder.model_id.split("/")[-1]
            dense = DenseRetriever(self.chunks, self._embedder, self.data / "index" / f"emb_{tag}.npy")
            self._hybrid = HybridRetriever(self.bm25, dense)
        return self._hybrid

    def db(self) -> DisclosureDB:
        return DisclosureDB(self.disclosures, retriever=self.bm25, classifier=self.classifier,
                            text_lookup=self.proc.cached_text, event_source=self.event_source)

    def system(self, name: str, llm, **cfgs):
        from .systems import make_system
        kw = {"llm": llm, **cfgs}
        if name == "A":
            kw["bm25"] = self.bm25
        elif name == "B":
            kw["hybrid"] = self.hybrid
        else:
            kw["db"] = self.db()
        return make_system(name, **kw)
