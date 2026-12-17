"""전체 상장사(data_full, 2,435개사) 데모용 색인.

평가용 130개사 색인(chunks.jsonl + rank-bm25)은 그대로 두고, 데모 검색 대상만 넓힌다.
문서 10만 건 규모라 평가용 방식(문서별 캐시 파일 수만 개, 청크 전체를 파이썬 dict로 메모리에)을 쓰면
Drive 입출력과 Colab RAM(약 12GB)이 감당하지 못한다. 그래서 저장 형식만 바꾼다.

  FULL/index/full_index.sqlite   docs(rcept_no, text) + chunks(id, chunk_id, rcept_no, 메타, text, tokens)
  FULL/index/bm25_full.npz        BM25 가중치 희소 행렬(청크 × 어휘, CSC) — rank-bm25 BM25Okapi 와 같은 점수
  FULL/index/bm25_vocab.json      어휘 → 열 번호
  FULL/index/full_index_info.json 문서·청크·어휘 수, 설정, 만든 시각

청크 분할·Kiwi 토큰·머리말은 평가용(preprocess.py)과 같은 함수를 쓴다.
SparseBM25Retriever 는 BM25Retriever 와 같은 search(query, top_k, corp_name=, start_date=, end_date=, rcept_no=)
인터페이스라 DisclosureDB·에이전트 코드를 그대로 쓴다.
"""
from __future__ import annotations

import json
import logging
import math
import multiprocessing
import sqlite3
import time
from array import array
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .doc_text import zip_to_text
from .preprocess import ChunkConfig, KiwiTokenizer, chunk_header, chunk_text
from .retrieval import Hit, _top, _ymd, norm_corp

log = logging.getLogger(__name__)

SQLITE_NAME = "full_index.sqlite"
MATRIX_NAME = "bm25_full.npz"
VOCAB_NAME = "bm25_vocab.json"
INFO_NAME = "full_index_info.json"
CHUNK_COLS = ("chunk_id", "rcept_no", "corp_name", "rcept_dt", "report_nm", "label", "header", "text")

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (rcept_no TEXT PRIMARY KEY, text TEXT);
CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, chunk_id TEXT, rcept_no TEXT, corp_name TEXT,
    rcept_dt TEXT, report_nm TEXT, label TEXT, header TEXT, text TEXT, tokens TEXT);
CREATE TABLE IF NOT EXISTS failed (rcept_no TEXT PRIMARY KEY, error TEXT);
"""


# ---------------------------------------------------------------- 1. 문서 → 텍스트·청크 (프로세스 병렬)
def _extract(args) -> tuple[str, str | None, list[str], str | None]:
    rno, zp, cfg = args
    try:
        text = zip_to_text(zp, main_only=cfg.main_only, drop_cover=cfg.drop_cover)
        return rno, text, chunk_text(text, cfg.max_chars, cfg.overlap_lines), None
    except Exception as e:  # 깨진 ZIP 등
        return rno, None, [], repr(e)[:300]


def connect(path: Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.executescript(SCHEMA)
    return con


def build_docs(full_dir: Path, cache_root: Path, db_path: Path, tokenizer: KiwiTokenizer | None = None,
               cfg: ChunkConfig = ChunkConfig(), workers: int | None = None, batch: int = 400,
               limit: int | None = None) -> dict:
    """manifest 의 status=ok 원문을 텍스트·청크·토큰으로 바꿔 SQLite 에 넣는다. 이미 넣은 문서는 건너뛴다(이어받기)."""
    full_dir, cache_root = Path(full_dir), Path(cache_root)
    tok = tokenizer or KiwiTokenizer()
    disc = pd.read_csv(full_dir / "interim" / "disclosures.csv", dtype=str)
    meta = disc.drop_duplicates("rcept_no").set_index("rcept_no")
    man = pd.read_csv(full_dir / "interim" / "doc_manifest.csv", dtype=str)
    man = man[man["status"].astype(str) == "ok"].drop_duplicates("rcept_no")
    con = connect(db_path)
    done = {r[0] for r in con.execute("SELECT rcept_no FROM docs")} | {r[0] for r in con.execute("SELECT rcept_no FROM failed")}
    todo = [(str(r.rcept_no), str(cache_root / r.zip_path)) for r in man.itertuples() if str(r.rcept_no) not in done]
    if limit is not None:
        todo = todo[:limit]
    next_id = (con.execute("SELECT MAX(id) FROM chunks").fetchone()[0] or -1) + 1
    log.info("원문 %d건 중 이미 처리 %d건, 남은 %d건", len(man), len(done), len(todo))
    t0, n_docs, n_chunks = time.time(), 0, 0
    # Kiwi 가 스레드를 쓰므로 fork 대신 spawn (fork 는 스레드 있는 프로세스에서 교착 위험)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for s in range(0, len(todo), batch):
            part = todo[s:s + batch]
            res = list(ex.map(_extract, [(r, z, cfg) for r, z in part], chunksize=8))
            rows_doc, rows_fail, pieces, owners = [], [], [], []
            for rno, text, chs, err in res:
                if err:
                    rows_fail.append((rno, err))
                    continue
                rows_doc.append((rno, text))
                m = meta.loc[rno].to_dict() if rno in meta.index else {}
                head = chunk_header(m)
                for i, p in enumerate(chs):
                    pieces.append(head + "\n" + p)
                    owners.append((rno, i, m, head, p))
            toks = tok.batch(pieces) if pieces else []
            rows_chunk = []
            for (rno, i, m, head, p), t in zip(owners, toks):
                rows_chunk.append((next_id, f"{rno}_{i:03d}", rno, _s(m.get("corp_name")), _s(m.get("rcept_dt")),
                                   _s(m.get("report_nm")), _s(m.get("label")), head, p, " ".join(t)))
                next_id += 1
            with con:
                con.executemany("INSERT OR REPLACE INTO docs VALUES (?, ?)", rows_doc)
                con.executemany("INSERT OR REPLACE INTO failed VALUES (?, ?)", rows_fail)
                con.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)", rows_chunk)
            n_docs += len(rows_doc)
            n_chunks += len(rows_chunk)
            el = time.time() - t0
            log.info("문서 %d/%d (청크 %d, 실패 누적 %d) %.0f초, 남은 예상 %.0f분", s + len(part), len(todo), n_chunks,
                     len(rows_fail), el, el / (s + len(part)) * (len(todo) - s - len(part)) / 60)
    con.close()
    return {"docs_added": n_docs, "chunks_added": n_chunks, "sec": round(time.time() - t0, 1)}


def _s(v) -> str:
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


# ---------------------------------------------------------------- 2. BM25 가중치 행렬 (rank-bm25 BM25Okapi 와 같은 식)
def bm25_matrix(token_rows, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
    """token_rows: 청크별 토큰 목록(빈 목록은 rank-bm25 처럼 ['<empty>']). → (CSC 가중치 행렬, 어휘 dict)

    BM25Okapi: idf = ln(N - n + 0.5) - ln(n + 0.5), 음수 idf 는 epsilon × 평균 idf 로 바꾼다.
    점수(q) = Σ_{질의 토큰} idf × tf·(k1+1) / (tf + k1·(1 - b + b·dl/avgdl)). 질의 토큰이 반복되면 반복해서 더한다.
    """
    from scipy import sparse
    vocab: dict[str, int] = {}
    indptr, indices, data, lens = array("q", [0]), array("i"), array("f"), array("i")
    for toks in token_rows:
        toks = toks or ["<empty>"]
        cnt: dict[int, int] = {}
        for t in toks:
            j = vocab.setdefault(t, len(vocab))
            cnt[j] = cnt.get(j, 0) + 1
        indices.extend(cnt.keys())
        data.extend(cnt.values())
        indptr.append(len(indices))
        lens.append(len(toks))
    n = len(lens)
    tf = sparse.csr_matrix((np.frombuffer(data, np.float32), np.frombuffer(indices, np.int32),
                            np.frombuffer(indptr, np.int64)), shape=(n, len(vocab)))
    dl = np.frombuffer(lens, np.int32).astype(np.float64)
    avgdl = dl.sum() / max(n, 1)
    df = np.bincount(tf.indices, minlength=len(vocab)).astype(np.float64)
    idf = np.log(n - df + 0.5) - np.log(df + 0.5)
    avg_idf = idf.sum() / max(len(idf), 1)
    idf[idf < 0] = epsilon * avg_idf
    rows = np.repeat(np.arange(n), np.diff(tf.indptr))
    t = tf.data.astype(np.float64)
    w = idf[tf.indices] * t * (k1 + 1) / (t + k1 * (1 - b + b * dl[rows] / avgdl))
    W = sparse.csr_matrix((w.astype(np.float32), tf.indices, tf.indptr), shape=tf.shape).tocsc()
    return W, vocab


def build_bm25(db_path: Path, out_dir: Path, k1: float = 1.5, b: float = 0.75) -> dict:
    from scipy import sparse
    con = sqlite3.connect(str(db_path))
    rows = (r[0].split(" ") if r[0] else [] for r in con.execute("SELECT tokens FROM chunks ORDER BY id"))
    t0 = time.time()
    W, vocab = bm25_matrix(rows, k1=k1, b=b)
    out_dir.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(out_dir / MATRIX_NAME, W, compressed=False)
    (out_dir / VOCAB_NAME).write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    n_docs = con.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
    n_fail = con.execute("SELECT COUNT(*) FROM failed").fetchone()[0]
    n_corp = con.execute("SELECT COUNT(DISTINCT corp_name) FROM chunks").fetchone()[0]
    con.close()
    info = {"docs": n_docs, "failed": n_fail, "corps_with_text": n_corp, "chunks": W.shape[0], "vocab": W.shape[1],
            "nnz": int(W.nnz), "k1": k1, "b": b, "chunk_config": json.loads(ChunkConfig().key()),
            "tokenizer": KiwiTokenizer().version, "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "bm25_sec": round(time.time() - t0, 1)}
    (out_dir / INFO_NAME).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info


# ---------------------------------------------------------------- 3. 검색기·텍스트 조회
class FullStore:
    """SQLite 에서 청크 메타(필터용 배열)를 한 번 읽고, 본문은 필요한 행만 꺼낸다."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.con = sqlite3.connect(str(self.db_path), check_same_thread=False)
        rows = self.con.execute("SELECT id, rcept_no, corp_name, rcept_dt FROM chunks ORDER BY id").fetchall()
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        assert (ids == np.arange(len(ids))).all(), "chunks.id 가 0부터 연속이어야 함"
        self.rcept = np.array([r[1] for r in rows])
        self.corp = np.array([norm_corp(r[2]) for r in rows])
        self.date = np.array([r[3] for r in rows])
        self.n = len(rows)

    def chunk(self, i: int) -> dict:
        r = self.con.execute(f"SELECT {', '.join(CHUNK_COLS)} FROM chunks WHERE id = ?", (int(i),)).fetchone()
        return dict(zip(CHUNK_COLS, r))

    def text(self, rcept_no: str) -> str | None:
        r = self.con.execute("SELECT text FROM docs WHERE rcept_no = ?", (str(rcept_no),)).fetchone()
        return r[0] if r else None

    def mask(self, corp_name=None, start_date=None, end_date=None, rcept_no=None) -> np.ndarray | None:
        """retrieval.ChunkFilter.mask 와 같은 규칙."""
        m = None
        if rcept_no:
            m = self.rcept == str(rcept_no)
        if corp_name and m is None:
            m = self.corp == norm_corp(corp_name)
        b, e = _ymd(start_date), _ymd(end_date)
        if b or e:
            dm = np.ones(self.n, bool)
            if b:
                dm &= self.date >= b
            if e:
                dm &= self.date <= e
            m = dm if m is None else (m & dm)
        return m


class SparseBM25Retriever:
    name = "bm25_full"

    def __init__(self, index_dir: Path, tokenizer: KiwiTokenizer | None = None, store: FullStore | None = None):
        from scipy import sparse
        index_dir = Path(index_dir)
        self.tok = tokenizer or KiwiTokenizer()
        self.W = sparse.load_npz(index_dir / MATRIX_NAME).tocsc()
        self.vocab = json.loads((index_dir / VOCAB_NAME).read_text(encoding="utf-8"))
        self.store = store or FullStore(index_dir / SQLITE_NAME)
        assert self.W.shape[0] == self.store.n, (self.W.shape, self.store.n)

    def scores(self, query: str) -> np.ndarray:
        cols: dict[int, int] = {}
        for t in self.tok(query):
            j = self.vocab.get(t)
            if j is not None:
                cols[j] = cols.get(j, 0) + 1
        if not cols:
            return np.zeros(self.W.shape[0])
        ids = np.fromiter(cols.keys(), np.int64)
        cnt = np.fromiter(cols.values(), np.float64)
        return np.asarray(self.W[:, ids] @ cnt).ravel()

    def search(self, query: str, top_k: int = 5, **filters) -> list[Hit]:
        s = self.scores(query)
        idx = _top(s, top_k, self.store.mask(**filters))
        out = []
        for r, i in enumerate(idx):
            c = self.store.chunk(i)
            out.append(Hit(c["chunk_id"], c["rcept_no"], float(s[i]), r + 1, c))
        return out


class FullResources:
    """데모용: 전체 상장사 목록(disclosures.csv) + 확대 색인 + 분류기 → DisclosureDB·에이전트."""

    def __init__(self, full_dir, classifier=None, tokenizer: KiwiTokenizer | None = None):
        self.full = Path(full_dir)
        self.tok = tokenizer or KiwiTokenizer()
        idx = self.full / "index"
        self.store = FullStore(idx / SQLITE_NAME)
        self.bm25 = SparseBM25Retriever(idx, self.tok, self.store)
        self.classifier = classifier
        self.disclosures = pd.read_csv(self.full / "interim" / "disclosures.csv", dtype=str)
        comp = self.full / "companies_full.csv"
        self.companies = pd.read_csv(comp, dtype=str) if comp.exists() else None

    def db(self):
        from .tools import DisclosureDB
        return DisclosureDB(self.disclosures, retriever=self.bm25, classifier=self.classifier,
                            text_lookup=self.store.text)

    def system(self, name: str, llm, **cfgs):
        from .systems import make_system
        if name == "A":
            return make_system("A", llm=llm, bm25=self.bm25, **cfgs)
        return make_system(name, llm=llm, db=self.db(), **cfgs)
