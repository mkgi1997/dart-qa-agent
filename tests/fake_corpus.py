"""가짜 공시 코퍼스: disclosures.csv + doc_manifest.csv + 원문 ZIP (수집 단계 산출물과 같은 배치·열).

값은 모두 가짜다. 실제 DART 원문 형식(표지 COVER, SECTION, TABLE/TR/TD)을 흉내 냈다.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dartqa.collect import enrich_disclosures


def _doc(title: str, rows: list[tuple[str, str]], para: str = "") -> str:
    trs = "".join(f"<TR><TD>{k}</TD><TD>{v}</TD></TR>" for k, v in rows)
    return (f'<?xml version="1.0" encoding="utf-8"?><DOCUMENT><DOCUMENT-NAME>주요사항보고서</DOCUMENT-NAME><BODY>'
            f"<COVER><COVER-TITLE>{title}</COVER-TITLE></COVER><SECTION-1><TITLE>{title}</TITLE>"
            f"<TABLE><TBODY>{trs}</TBODY></TABLE><P>{para}</P></SECTION-1></BODY></DOCUMENT>")


# (corp_code, corp_name, corp_cls, rcept_no, report_nm, 본문 제목, 표 행, 문단)
DOCS = [
    ("00999001", "가나바이오", "K", "20260312000001", "주요사항보고서(유상증자결정)", "유상증자 결정",
     [("1. 신주의 종류와 수", "보통주식 2,000,000주"), ("2. 자금조달의 목적", "운영자금 15,000,000,000원"),
      ("3. 증자방식", "제3자배정증자"), ("4. 신주 발행가액", "7,500원")], "제3자배정 대상자는 ㈜바이오홀딩스이다."),
    ("00999001", "가나바이오", "K", "20260820000002", "[기재정정]주요사항보고서(유상증자결정)", "유상증자 결정 (정정)",
     [("정정사항", "신주 발행가액"), ("정정 전", "7,500원"), ("정정 후", "7,200원")], ""),
    ("00999001", "가나바이오", "K", "20261002000003", "주요사항보고서(전환사채권발행결정)", "전환사채권 발행결정",
     [("1. 사채의 종류", "무기명식 이권부 무보증 사모 전환사채"), ("2. 사채의 권면총액", "30,000,000,000원"),
      ("3. 전환가액", "12,500원"), ("4. 사채만기일", "2029-10-02")], "자금조달의 목적은 시설자금이다."),
    ("00126380", "삼성전자", "Y", "20250515000004", "단일판매ㆍ공급계약체결", "단일판매ㆍ공급계약체결",
     [("1. 판매ㆍ공급계약 내용", "반도체 메모리 공급"), ("2. 계약금액", "52,300,000,000원"),
      ("3. 계약상대방", "오메가전자"), ("4. 계약기간", "2025-05-15 ~ 2026-05-14")], ""),
    ("00126380", "삼성전자", "Y", "20260110000005", "주요사항보고서(자기주식취득결정)", "자기주식 취득 결정",
     [("1. 취득예정주식", "보통주식 50,000,000주"), ("2. 취득예정금액", "3,000,000,000,000원"),
      ("3. 취득목적", "주주가치 제고 및 소각"), ("4. 취득방법", "장내 직접 취득")], ""),
    ("00126380", "삼성전자", "Y", "20260601000006", "현금ㆍ현물배당결정", "현금ㆍ현물배당 결정",
     [("1. 배당구분", "분기배당"), ("2. 1주당 배당금", "361원")], ""),
    ("00999003", "다라로보틱스", "K", "20260301000007", "최대주주변경", "최대주주 변경",
     [("변경 전 최대주주", "김철수"), ("변경 후 최대주주", "㈜다라홀딩스"), ("변경사유", "주식양수도계약에 따른 경영권 변경")], ""),
    ("00999003", "다라로보틱스", "K", "20260715000008", "주요사항보고서(유상증자결정)", "유상증자 결정",
     [("1. 신주의 종류와 수", "보통주식 1,000,000주"), ("2. 자금조달의 목적", "시설자금 8,000,000,000원")]
     + [(f"{i}. 기타 투자판단 참고사항 {i}", "해당사항 없음 " * 8) for i in range(5, 40)], ""),
]


def _zip(name: str, xml: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, xml.encode("utf-8"))
    return buf.getvalue()


def make_corpus(root: Path) -> Path:
    data = Path(root)
    cache = data / "raw" / "dart_cache"
    items, man = [], []
    for corp_code, corp, cls, rno, title, head, rows, para in DOCS:
        items.append({"corp_code": corp_code, "corp_name": corp, "stock_code": "000000", "corp_cls": cls,
                      "report_nm": title, "rcept_no": rno, "flr_nm": corp, "rcept_dt": rno[:8], "rm": ""})
        rel = Path("document") / f"rcept_no={rno}.zip"
        (cache / rel).parent.mkdir(parents=True, exist_ok=True)
        (cache / rel).write_bytes(_zip(f"{rno}.xml", _doc(head, rows, para)))
        man.append({"rcept_no": rno, "corp_code": corp_code, "corp_name": corp, "rcept_dt": rno[:8],
                    "status": "ok", "zip_path": str(rel)})
    # 원문 없는 목록 전용 공시 (list_disclosures 개수에만 잡힘)
    items.append({"corp_code": "00999001", "corp_name": "가나바이오", "stock_code": "000000", "corp_cls": "K",
                  "report_nm": "주요사항보고서(유상증자결정)", "rcept_no": "20250210000009", "flr_nm": "가나바이오",
                  "rcept_dt": "20250210", "rm": ""})
    man.append({"rcept_no": "20250210000009", "corp_code": "00999001", "corp_name": "가나바이오",
                "rcept_dt": "20250210", "status": "missing", "zip_path": ""})
    (data / "interim").mkdir(parents=True, exist_ok=True)
    enrich_disclosures(items).to_csv(data / "interim" / "disclosures.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(man).to_csv(data / "interim" / "doc_manifest.csv", index=False, encoding="utf-8-sig")
    return data


class HashEmbedder:
    """가짜 임베딩: 글자 2-gram 해시 bag 벡터(정규화). embeddinggemma 자리에 끼워 하이브리드 흐름을 시험한다."""
    model_id = "fake/hash-embedder"

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.calls = 0

    def _vec(self, t: str) -> np.ndarray:
        import zlib
        v = np.zeros(self.dim, np.float32)
        t = t.replace(" ", "")
        for i in range(len(t) - 1):
            v[zlib.crc32(t[i:i + 2].encode()) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_queries(self, texts):
        self.calls += 1
        return np.stack([self._vec(t) for t in texts])

    def encode_documents(self, texts):
        self.calls += 1
        return np.stack([self._vec(t) for t in texts])


# ---------------------------------------------------------------- pytest 고정물 (테스트 파일에서 import 해서 쓴다)
@pytest.fixture(scope="session")
def tokenizer():
    from dartqa.preprocess import KiwiTokenizer
    return KiwiTokenizer()


@pytest.fixture()
def corpus(tmp_path):
    return make_corpus(tmp_path / "data")


@pytest.fixture()
def resources(corpus, tokenizer):
    from dartqa.pipeline import Resources
    return Resources(corpus, embedder=HashEmbedder(), tokenizer=tokenizer)
