import pandas as pd
import pytest

from dartqa.classifier import MASK, bootstrap_f1, load_classifier, mask_event_names, prepare_text, select_docs
from dartqa.labels import LABELS
from dartqa.preprocess import DocProcessor
from fake_corpus import corpus, resources, tokenizer  # noqa: F401


@pytest.mark.parametrize("text", [
    "주요사항보고서(유상증자결정)", "유상증자 결정", "유 상 증 자 결 정", "전환사채권 발행결정",
    "자기주식 취득 결정", "단일판매ㆍ공급계약체결", "단일판매 · 공급계약 체결", "단일판매공급계약체결",
    "최대주주 변경", "유무상증자결정",
])
def test_mask_event_names(text):
    assert mask_event_names(text).count(MASK) == 1
    assert "결정" not in mask_event_names(text).replace(MASK, "") or "주요사항보고서" in text


def test_mask_keeps_content_words():
    t = "1. 사채의 종류 | 전환사채\n신주의 종류와 수 | 보통주식\n변경 전 최대주주 | 김철수\n자기주식 처분 결정"
    assert mask_event_names(t) == t


def test_prepare_text_truncates():
    assert len(prepare_text("가" * 9000, max_chars=100)) == 100


def test_select_docs(corpus):  # noqa: F811
    disc = pd.read_csv(corpus / "interim" / "disclosures.csv", dtype=str)
    man = pd.read_csv(corpus / "interim" / "doc_manifest.csv", dtype=str)
    docs, excluded = select_docs(disc, man)
    assert "20260820000002" not in set(docs["rcept_no"])        # 정정 공시 제외
    assert "20250210000009" not in set(docs["rcept_no"])        # 원문 없음 제외
    assert excluded.loc["정정 공시"].sum() == 1
    assert excluded.loc["원문 없음"].sum() == 1
    assert set(docs["split"]) <= {"train", "valid", "test"}
    assert "report_nm" in docs  # 메타데이터로만 보관, 입력에는 쓰지 않음


def test_bootstrap_f1_shape():
    y = ["기타"] * 20 + ["최대주주변경"] * 5
    p = ["기타"] * 19 + ["최대주주변경"] * 6
    r = bootstrap_f1(y, p, n_boot=50)
    assert list(r.index) == LABELS + ["Macro-F1"]
    assert r.loc["기타", "ci_low"] <= r.loc["기타", "f1"] <= r.loc["기타", "ci_high"]
    assert r.loc["최대주주변경", "support"] == 5


def test_tfidf_roundtrip_and_tool(corpus, tmp_path, resources):  # noqa: F811
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    from dartqa.classifier import TfidfLRClassifier
    disc = pd.read_csv(corpus / "interim" / "disclosures.csv", dtype=str)
    man = pd.read_csv(corpus / "interim" / "doc_manifest.csv", dtype=str)
    docs, _ = select_docs(disc, man)
    proc = DocProcessor(corpus)
    texts = [prepare_text(proc.doc_text(r.rcept_no, r.zip_path)) for r in docs.itertuples()]
    assert all("유상증자 결정" not in t and "자기주식 취득 결정" not in t for t in texts)
    pipe = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3)), LogisticRegression(max_iter=500))
    pipe.fit(texts, docs["label"])
    clf = TfidfLRClassifier(pipe)
    clf.save(tmp_path / "m", {"note": "test"})
    clf2 = load_classifier(tmp_path / "m")
    lab, prob = clf2.predict(texts[0])
    assert lab in LABELS and 0 <= prob <= 1
    # classify_event 도구에 끼워 쓰기 (원문 캐시 텍스트 → 분류기 내부에서 같은 전처리)
    resources.classifier = clf2
    db = resources.db()
    r = db.classify_event(rcept_no=docs["rcept_no"].iloc[0])
    assert r["classifier"] == "tfidf_lr" and r["label"] in LABELS
