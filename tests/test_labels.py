import pytest

from dartqa.labels import label_title, parse_title, split_prefixes


@pytest.mark.parametrize("title,label", [
    ("주요사항보고서(유상증자결정)", "유상증자결정"),
    ("주요사항보고서 (유상증자 결정)", "유상증자결정"),
    ("[기재정정]주요사항보고서(유상증자결정)", "유상증자결정"),
    ("주요사항보고서(유무상증자결정)", "유상증자결정"),
    ("주요사항보고서(무상증자결정)", "기타"),
    ("유상증자결정(자회사의 주요경영사항)", "유상증자결정"),
    ("주요사항보고서(전환사채권발행결정)", "전환사채권발행결정"),
    ("주요사항보고서(교환사채권발행결정)", "기타"),
    ("주요사항보고서(신주인수권부사채권발행결정)", "기타"),
    ("주요사항보고서(자기주식취득결정)", "자기주식취득결정"),
    ("주요사항보고서(자기주식처분결정)", "기타"),
    ("주요사항보고서(자기주식취득신탁계약체결결정)", "기타"),
    ("자기주식취득결과보고서", "기타"),
    ("단일판매ㆍ공급계약체결", "단일판매·공급계약체결"),
    ("단일판매·공급계약체결(자율공시)", "단일판매·공급계약체결"),
    ("[기재정정]단일판매ㆍ공급계약체결", "단일판매·공급계약체결"),
    ("단일판매ㆍ공급계약해지", "기타"),
    ("최대주주변경", "최대주주변경"),
    ("최대주주변경을수반하는주식양수도계약체결", "기타"),
    ("최대주주등소유주식변동신고서", "기타"),
    ("현금ㆍ현물배당결정", "기타"),
])
def test_label(title, label):
    assert label_title(title) == label


def test_prefixes_and_flags():
    pre, base = split_prefixes("[기재정정][첨부추가] 주요사항보고서(유상증자결정)")
    assert pre == ["기재정정", "첨부추가"] and base == "주요사항보고서(유상증자결정)"
    info = parse_title("[기재정정]주요사항보고서(유상증자결정)", rm="유정")
    assert info.is_correction and info.later_corrected and not info.is_withdrawn
    assert parse_title("[철회]최대주주변경").is_withdrawn
    assert parse_title("유상증자결정(자회사의 주요경영사항)").is_subsidiary
    assert parse_title("단일판매ㆍ공급계약체결(자율공시)").is_autonomous
    assert not parse_title("최대주주변경", rm="코").later_corrected
