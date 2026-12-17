"""원문 ZIP → 텍스트 → 청크 → Kiwi 토큰. 문서별 결과를 캐시한다.

데이터 배치 (DATA = config.data_dir()):
  DATA/raw/dart_cache/...zip      수집 단계의 원문 (doc_manifest.csv 의 zip_path 는 이 폴더 기준 상대경로)
  DATA/interim/doc_text/<rcept_no>.txt     원문 텍스트 캐시 (표는 '셀 | 셀' 행 단위)
  DATA/interim/doc_chunks/<rcept_no>.json  청크 + 토큰 캐시 (설정이 바뀌면 다시 만든다)
  DATA/interim/chunks.jsonl        전체 청크 (검색 색인 입력)

청크는 줄 단위로 묶는다. 표 한 행은 한 줄이므로 행 중간에서 잘리지 않는다.
검색용 텍스트에는 '회사명 · 날짜 · 공시 제목' 머리말을 붙인다(RAG·에이전트 검색용).
분류기 입력과는 별개다: 분류기는 제목을 쓰지 않는다(labels.py 참고).
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from .doc_text import zip_to_text

log = logging.getLogger(__name__)

# BM25에 남기는 품사: 일반·고유명사, 수사, 동사·형용사 어간, 어근, 외국어·한자·숫자
KEEP_TAGS = ("NNG", "NNP", "NR", "VV", "VA", "XR", "SL", "SH", "SN")


class KiwiTokenizer:
    """Kiwi 형태소 분석 → 검색용 토큰 목록. Kiwi 객체는 처음 쓸 때 만든다(로드 약 1초)."""

    def __init__(self, keep_tags: tuple[str, ...] = KEEP_TAGS, num_workers: int = -1):  # -1 = 모든 코어
        self.keep_tags = keep_tags
        self.num_workers = num_workers
        self._kiwi = None

    @property
    def kiwi(self):
        if self._kiwi is None:
            from kiwipiepy import Kiwi
            self._kiwi = Kiwi(num_workers=self.num_workers)
        return self._kiwi

    @property
    def version(self) -> str:
        import kiwipiepy
        return f"kiwipiepy-{kiwipiepy.__version__}|{','.join(self.keep_tags)}"

    def _filter(self, toks) -> list[str]:
        out = []
        for t in toks:
            tag = t.tag.split("-")[0]  # 'VV-R' 같은 세부 태그
            if tag not in self.keep_tags:
                continue
            form = t.form.replace(",", "") if tag == "SN" else t.form.lower()
            if tag in ("VV", "VA"):
                form += "다"  # 어간 → 기본형 (결정하 → 결정하다 처럼 일관되게)
            out.append(form)
        return out

    def __call__(self, text: str) -> list[str]:
        return self._filter(self.kiwi.tokenize(text))

    def batch(self, texts: list[str]) -> list[list[str]]:
        if len(texts) < 2:
            return [self(t) for t in texts]
        return [self._filter(toks) for toks in self.kiwi.tokenize(texts)]


@dataclass(frozen=True)
class ChunkConfig:
    max_chars: int = 700        # 청크 최대 글자 수 (E4B 문맥 길이 고려: 상위 5개 ≈ 3,500자)
    overlap_lines: int = 1      # 앞 청크의 마지막 N줄을 다음 청크 앞에 반복
    main_only: bool = True      # 첨부 문서 제외, 본문만
    drop_cover: bool = False    # 표지 제거 여부 (검색에는 표지도 유용해 기본 유지)

    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def chunk_text(text: str, max_chars: int = 700, overlap_lines: int = 1) -> list[str]:
    """줄 단위로 max_chars 이하가 되게 묶는다. 한 줄이 너무 길면 그 줄만 글자 수로 자른다."""
    lines: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        while len(line) > max_chars:
            cut = line.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            lines.append(line[:cut].strip())
            line = line[cut:].strip()
        if line:
            lines.append(line)
    chunks, cur, size = [], [], 0
    for line in lines:
        if cur and size + len(line) + 1 > max_chars:
            chunks.append("\n".join(cur))
            keep = cur[-overlap_lines:] if overlap_lines else []
            if sum(len(x) + 1 for x in keep) + len(line) > max_chars:
                keep = []
            cur, size = list(keep), sum(len(x) + 1 for x in keep)
        cur.append(line)
        size += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def chunk_header(meta: dict) -> str:
    d = str(meta.get("rcept_dt", ""))
    d = f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 else d
    return f"{meta.get('corp_name', '')} · {d} · {meta.get('report_nm', '')}"


META_COLS = ["rcept_no", "corp_code", "corp_name", "rcept_dt", "report_nm", "label", "split"]


class DocProcessor:
    """문서 하나를 텍스트·청크·토큰으로 바꾸고 캐시한다."""

    def __init__(self, data: Path, tokenizer: KiwiTokenizer | None = None, cfg: ChunkConfig = ChunkConfig()):
        self.data = Path(data)
        self.cache_root = self.data / "raw" / "dart_cache"
        self.text_dir = self.data / "interim" / "doc_text"
        self.chunk_dir = self.data / "interim" / "doc_chunks"
        self.tok = tokenizer or KiwiTokenizer()
        self.cfg = cfg

    def doc_text(self, rcept_no: str, zip_path: str | Path) -> str:
        cache = self.text_dir / f"{rcept_no}.txt"
        if cache.exists():
            return cache.read_text(encoding="utf-8")
        zp = Path(zip_path)
        if not zp.is_absolute():
            zp = self.cache_root / zp
        text = zip_to_text(zp, main_only=self.cfg.main_only, drop_cover=self.cfg.drop_cover)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(cache)
        return text

    def cached_text(self, rcept_no: str) -> str | None:
        p = self.text_dir / f"{rcept_no}.txt"
        return p.read_text(encoding="utf-8") if p.exists() else None

    def doc_chunks(self, meta: dict, zip_path: str | Path) -> list[dict]:
        rno = str(meta["rcept_no"])
        cache = self.chunk_dir / f"{rno}.json"
        key = self.cfg.key() + "|" + self.tok.version
        if cache.exists():
            obj = json.loads(cache.read_text(encoding="utf-8"))
            if obj.get("key") == key:
                return obj["chunks"]
        text = self.doc_text(rno, zip_path)
        pieces = chunk_text(text, self.cfg.max_chars, self.cfg.overlap_lines)
        header = chunk_header(meta)
        toks = self.tok.batch([header + "\n" + p for p in pieces]) if pieces else []
        base = {c: (None if pd.isna(meta.get(c)) else str(meta.get(c))) for c in META_COLS if c in meta}
        chunks = [
            {**base, "chunk_id": f"{rno}_{i:03d}", "chunk_idx": i, "header": header, "text": p, "tokens": t}
            for i, (p, t) in enumerate(zip(pieces, toks))
        ]
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps({"key": key, "n_chars": len(text), "chunks": chunks}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(cache)
        return chunks


def build_chunks(data: Path, manifest: pd.DataFrame, disclosures: pd.DataFrame,
                 processor: DocProcessor | None = None, out_path: Path | None = None) -> list[dict]:
    """status == ok 인 원문 전부를 청크로 만들어 chunks.jsonl 에 쓴다. 문서별 캐시로 이어서 실행된다."""
    data = Path(data)
    proc = processor or DocProcessor(data)
    out_path = out_path or data / "interim" / "chunks.jsonl"
    meta = disclosures.drop_duplicates("rcept_no").set_index("rcept_no")
    ok = manifest[manifest["status"].astype(str) == "ok"]
    all_chunks: list[dict] = []
    failed = []
    for n, (_, row) in enumerate(ok.iterrows(), 1):
        rno = str(row["rcept_no"])
        m = {"rcept_no": rno, **(meta.loc[rno].to_dict() if rno in meta.index else row.to_dict())}
        try:
            all_chunks.extend(proc.doc_chunks(m, row["zip_path"]))
        except Exception as e:  # 깨진 ZIP 등은 건너뛰고 기록
            failed.append((rno, repr(e)))
        if n % 500 == 0:
            log.info("청크 %d/%d 문서 (누적 %d 청크)", n, len(ok), len(all_chunks))
    write_jsonl(all_chunks, out_path)
    if failed:
        log.warning("처리 실패 %d건: %s", len(failed), failed[:5])
    log.info("문서 %d건 → 청크 %d개 → %s", len(ok) - len(failed), len(all_chunks), out_path)
    return all_chunks


def write_jsonl(rows: Iterable[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def chunk_stats(chunks: list[dict]) -> pd.DataFrame:
    """리포트 '데이터 특성'용: 청크 길이·문서당 청크 수 요약."""
    df = pd.DataFrame({"rcept_no": [c["rcept_no"] for c in chunks], "chars": [len(c["text"]) for c in chunks],
                       "tokens": [len(c["tokens"]) for c in chunks]})
    per_doc = df.groupby("rcept_no").size().rename("chunks_per_doc")
    return pd.concat([df[["chars", "tokens"]].describe(), per_doc.describe().to_frame()], axis=1).round(1)
