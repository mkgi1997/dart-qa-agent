"""document.xml(ZIP) → 평문 텍스트. 표는 행 단위 텍스트('셀 | 셀 | 셀')로 바꾼다.

DART 원문 XML은 형식이 엄격하지 않은 경우가 있어 BeautifulSoup + lxml(HTML 모드)로 관대하게 파싱한다.
"""
from __future__ import annotations

import re
import warnings
import zipfile
from pathlib import Path

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)  # 형식이 느슨한 DART XML을 일부러 HTML 모드로 읽음

CELL_TAGS = ["td", "th", "te", "tu"]
BLOCK_TAGS = ["p", "title", "tr", "section-1", "section-2", "section-3", "br", "div", "pgbrk", "library",
              "document-name", "cover-title", "company-name"]  # 표지 요소가 본문과 붙지 않게


def read_zip_members(zip_path: str | Path) -> list[tuple[str, str]]:
    """(파일명, 디코딩된 내용) 목록. 본문(접수번호.xml)을 먼저, 첨부를 뒤에 둔다."""
    out = []
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(z.namelist(), key=lambda n: (len(Path(n).stem) != 14, n))
        for name in names:
            raw = z.read(name)
            for enc in ("utf-8", "cp949", "euc-kr"):
                try:
                    out.append((name, raw.decode(enc)))
                    break
                except UnicodeDecodeError:
                    continue
            else:
                out.append((name, raw.decode("utf-8", errors="replace")))
    return out


def _clean(s: str) -> str:
    s = s.replace("\xa0", " ")
    return re.sub(r"[ \t]+", " ", s).strip()


def xml_to_text(xml: str, drop_cover: bool = False) -> str:
    soup = BeautifulSoup(xml, "lxml")
    if drop_cover:
        for tag in soup.find_all("cover"):
            tag.decompose()
    # 안쪽 표부터 행 단위 텍스트로 치환
    for table in reversed(soup.find_all("table")):
        lines = []
        for tr in table.find_all("tr"):
            cells = [_clean(c.get_text(" ")) for c in tr.find_all(CELL_TAGS)]
            cells = [c for c in cells if c]
            if cells:
                lines.append(" | ".join(cells))
        table.replace_with("\n" + "\n".join(lines) + "\n")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_after("\n")
    text = soup.get_text()
    lines = [_clean(l) for l in text.splitlines()]
    return "\n".join(l for l in lines if l)


def zip_to_text(zip_path: str | Path, main_only: bool = True, drop_cover: bool = False) -> str:
    members = read_zip_members(zip_path)
    if main_only:
        members = members[:1]
    return "\n\n".join(xml_to_text(c, drop_cover=drop_cover) for _, c in members)
