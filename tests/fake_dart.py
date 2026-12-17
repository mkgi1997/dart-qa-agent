"""OpenDART 모의 서버 (requests.Session 대체). 실제 키 없이 수집 코드 흐름을 시험한다.

응답 형식은 OpenDART 개발가이드의 필드명을 따랐다. 값은 가짜다.
"""
from __future__ import annotations

import io
import json
import zipfile

CORPS = [
    ("00126380", "삼성전자", "005930", "Y"),
    ("00999001", "가나바이오", "123456", "K"),
    ("00999002", "다라스팩1호", "654321", "K"),
]

TITLES = [
    "주요사항보고서(유상증자결정)",
    "[기재정정]주요사항보고서(유상증자결정)",
    "주요사항보고서(전환사채권발행결정)",
    "주요사항보고서(자기주식취득결정)",
    "주요사항보고서(자기주식처분결정)",
    "단일판매ㆍ공급계약체결",
    "단일판매ㆍ공급계약해지",
    "최대주주변경",
    "최대주주변경을수반하는주식양수도계약체결",
    "현금ㆍ현물배당결정",
    "타법인주식및출자증권취득결정",
    "기타시장안내",
]

SAMPLE_DOC = """<?xml version="1.0" encoding="utf-8"?>
<DOCUMENT><DOCUMENT-NAME ACODE="11302">주요사항보고서</DOCUMENT-NAME>
<BODY><COVER><COVER-TITLE>주요사항보고서(유상증자 결정)</COVER-TITLE></COVER>
<SECTION-1><TITLE>유상증자 결정</TITLE>
<TABLE><TBODY>
<TR><TD>1. 신주의 종류와 수</TD><TD>보통주식 (주)</TD><TD>1,000,000</TD></TR>
<TR><TD>2. 자금조달의 목적</TD><TD>운영자금 (원)</TD><TD>5,000,000,000</TD></TR>
</TBODY></TABLE>
<P>3. 증자방식 : 주주배정후 실권주 일반공모 &amp; 기타</P>
</SECTION-1></BODY></DOCUMENT>"""


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, b in files.items():
            z.writestr(n, b)
    return buf.getvalue()


def corp_code_zip() -> bytes:
    rows = "".join(
        f"<list><corp_code>{c}</corp_code><corp_name>{n}</corp_name><stock_code>{s}</stock_code><modify_date>20240101</modify_date></list>"
        for c, n, s, _ in CORPS
    ) + "<list><corp_code>00000009</corp_code><corp_name>비상장</corp_name><stock_code> </stock_code><modify_date>20240101</modify_date></list>"
    return _zip({"CORPCODE.xml": f"<result>{rows}</result>".encode()})


def make_items(corp_code: str, bgn: str, end: str, ty: str) -> list[dict]:
    meta = next(x for x in CORPS if x[0] == corp_code)
    items = []
    year = int(bgn[:4])
    for i, t in enumerate(TITLES):
        is_b = t.startswith("주요사항") or t.startswith("[")
        if (ty == "B") != is_b:
            continue
        dt = f"{year}{(i % 11) + 1:02d}15"
        if not (bgn <= dt <= end):
            continue
        items.append({
            "corp_code": corp_code, "corp_name": meta[1], "stock_code": meta[2], "corp_cls": meta[3],
            "report_nm": t, "rcept_no": f"{dt}{int(corp_code) % 1000:03d}{i:03d}", "flr_nm": meta[1],
            "rcept_dt": dt, "rm": "유정" if i == 0 else ("코" if meta[3] == "K" else "유"),
        })
    return items


class FakeResponse:
    def __init__(self, body: bytes, status_code: int = 200):
        self.content = body
        self.status_code = status_code

    def json(self):
        return json.loads(self.content)

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, fail_first: int = 0, limit_after: int | None = None):
        self.calls: list[tuple[str, dict]] = []
        self.fail_first = fail_first
        self.limit_after = limit_after

    def _json(self, d) -> FakeResponse:
        return FakeResponse(json.dumps(d, ensure_ascii=False).encode())

    def get(self, url, params=None, timeout=None):
        ep = url.rsplit("/", 1)[-1]
        p = dict(params or {})
        assert p.pop("crtfc_key") == "TESTKEY"
        self.calls.append((ep, p))
        if self.fail_first > 0:
            self.fail_first -= 1
            return FakeResponse(b"server error", 503)
        if self.limit_after is not None and len(self.calls) > self.limit_after:
            if ep.endswith(".xml"):
                return FakeResponse("<result><status>020</status><message>요청 제한을 초과하였습니다.</message></result>".encode())
            return self._json({"status": "020", "message": "요청 제한을 초과하였습니다."})
        if ep == "corpCode.xml":
            return FakeResponse(corp_code_zip())
        if ep == "list.json":
            if "corp_code" in p:
                items = make_items(p["corp_code"], p["bgn_de"], p["end_de"], p.get("pblntf_ty", "B"))
            else:  # 시장 전체 조회 (선정용)
                items = [it for c in CORPS if c[3] == p.get("corp_cls") for it in make_items(c[0], p["bgn_de"], p["end_de"], "B")]
            if not items:
                return self._json({"status": "013", "message": "조회된 데이타가 없습니다."})
            size = int(p["page_count"])
            page = int(p["page_no"])
            total_page = (len(items) + size - 1) // size
            return self._json({"status": "000", "message": "정상", "page_no": page, "page_count": size,
                               "total_count": len(items), "total_page": total_page,
                               "list": items[(page - 1) * size: page * size]})
        if ep == "document.xml":
            if p["rcept_no"].endswith("011"):  # 원문 없음 시나리오
                return FakeResponse("<result><status>014</status><message>파일이 존재하지 않습니다.</message></result>".encode())
            return FakeResponse(_zip({f"{p['rcept_no']}.xml": SAMPLE_DOC.encode("utf-8"),
                                      f"{p['rcept_no']}_00760.xml": "<DOCUMENT><P>첨부</P></DOCUMENT>".encode("cp949")}))
        if ep in ("piicDecsn.json", "cvbdIsDecsn.json", "tsstkAqDecsn.json", "pifricDecsn.json"):
            if ep == "pifricDecsn.json" or p["corp_code"] != "00126380":
                return self._json({"status": "013", "message": "조회된 데이타가 없습니다."})
            row = {"rcept_no": f"{p['bgn_de'][:4]}0115380000", "corp_cls": "Y", "corp_code": p["corp_code"], "corp_name": "삼성전자"}
            if ep == "piicDecsn.json":
                row.update(fdpp_fclt="1,000,000", fdpp_op="2,500,000", fdpp_dtrp="-", fdpp_etc="")
            elif ep == "cvbdIsDecsn.json":
                row.update(bd_fta="30,000,000,000")
            else:
                row.update(aqpln_prc_ostk="10,000,000,000", aqpln_prc_estk="-")
            return self._json({"status": "000", "message": "정상", "list": [row]})
        return FakeResponse(b"not found", 404)
