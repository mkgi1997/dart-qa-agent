"""공시 이벤트 분류기: 본문 텍스트 → 5개 이벤트 + 기타.

학습은 notebooks/02_train_classifier.ipynb 에서 하고, 여기에는 학습·추론이 같이 쓰는 부분만 둔다.

라벨 누수 처리 (리포트 '데이터' 절에 그대로 옮길 수 있게 명시)
- 라벨은 제목(report_nm) 규칙으로 만들고(labels.py), 분류기 입력에는 제목을 넣지 않는다.
- 그런데 본문 표지·첫 제목에도 '유상증자 결정' 같은 이벤트명이 그대로 들어 있다. 이 문구를 그대로 두면
  분류기는 제목을 다시 읽는 셈이므로, 학습·추론 모두 mask_event_names()로 이벤트명 문구를 [EVENT]로 가린다.
  (표지를 통째로 지우는 방식 drop_cover 는 추론 때 들어오는 캐시 텍스트와 형식이 달라져서 쓰지 않는다)
- 가리는 것은 '결정/체결/변경'까지 붙은 공시명 문구뿐이다. '전환사채', '신주' 같은 일반 단어는 본문 내용이므로 남긴다.

학습 대상 문서 (select_docs)
- 원문 ZIP을 받은(status=ok) 공시 중 원공시만: 정정 공시([기재정정] 등), 철회 공시, 자회사의 주요경영사항은 뺀다.
  정정 공시 본문은 '정정 전/정정 후' 표가 중심이라 원공시와 분포가 다르고, 자회사 공시는 회사 본인의 결정이 아니다.
  이후 정정된 원공시(later_corrected)는 본문이 이벤트 결정 그 자체이므로 포함한다.
- 기간 분할은 config.SPLITS (rcept_dt 기준).
- '기타'는 수집 때 분할별로 이벤트 수만큼 무작위 표본을 받았으므로(collect.select_documents) 실제 공시 분포보다
  이벤트 비율이 높다. 테스트 점수는 이 표본 분포 기준이다.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .labels import EVENTS, LABELS, OTHER

MAX_CHARS = 5000          # 본문 앞부분만 사용 (주요사항보고서 핵심 표는 앞쪽에 있다)
MASK = "[EVENT]"

# 가릴 공시명 문구. 글자 사이 공백·가운뎃점 변형을 허용한다.
_MASK_PHRASES = [
    "유무상증자결정", "유상증자결정", "전환사채권발행결정", "자기주식취득결정",
    "단일판매·공급계약체결", "최대주주변경",
]
_DOT = "[·ㆍ•‧∙・.]"


def _phrase_re(p: str) -> str:
    parts = []
    for ch in p:
        parts.append(rf"{_DOT}?" if ch == "·" else re.escape(ch))
    return r"\s*".join(parts)


_MASK_RE = re.compile("|".join(_phrase_re(p) for p in sorted(_MASK_PHRASES, key=len, reverse=True)))


def mask_event_names(text: str) -> str:
    return _MASK_RE.sub(MASK, text or "")


def prepare_text(text: str, max_chars: int = MAX_CHARS) -> str:
    """학습·추론 공통 입력 변환: 이벤트명 가리기 → 공백 정리 → 앞부분 자르기."""
    t = mask_event_names(text)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t[:max_chars]


def _truthy(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def select_docs(disc: pd.DataFrame, manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """분류기용 문서 표와 제외 내역표를 돌려준다. 열: rcept_no, corp_name, rcept_dt, report_nm, label, split, zip_path"""
    d = disc.copy()
    d["rcept_no"] = d["rcept_no"].astype(str)
    d = d.drop_duplicates("rcept_no")
    m = manifest.copy()
    m["rcept_no"] = m["rcept_no"].astype(str)
    m = m.drop_duplicates("rcept_no")[["rcept_no", "status", "zip_path"]]
    df = d.merge(m, on="rcept_no", how="inner")
    reasons = pd.Series("", index=df.index)
    for col, why in [("is_correction", "정정 공시"), ("is_withdrawn", "철회 공시"), ("is_subsidiary", "자회사 공시")]:
        if col in df:
            reasons = reasons.where(~(_truthy(df[col]) & (reasons == "")), why)
    reasons = reasons.where(~((df["status"].astype(str) != "ok") & (reasons == "")), "원문 없음")
    reasons = reasons.where(~(df["split"].isna() & (reasons == "")), "기간 밖")
    excluded = (df.assign(reason=reasons)[reasons != ""]
                .groupby(["reason", "label"]).size().unstack(fill_value=0))
    keep = df[reasons == ""]
    cols = ["rcept_no", "corp_name", "rcept_dt", "report_nm", "label", "split", "zip_path"]
    return keep[cols].sort_values(["rcept_dt", "rcept_no"]).reset_index(drop=True), excluded


# ---------------------------------------------------------------- 평가
def bootstrap_f1(y_true, y_pred, labels=LABELS, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05) -> pd.DataFrame:
    """클래스별 F1·Macro-F1의 점추정 + 부트스트랩 백분위 신뢰구간(문서 단위 복원추출)."""
    from sklearn.metrics import f1_score
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    point = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    boots = np.empty((n_boot, len(labels)))
    for b in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        boots[b] = f1_score(y_true[idx], y_pred[idx], labels=labels, average=None, zero_division=0)
    macro_b = boots.mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2], axis=0)
    support = [(y_true == l).sum() for l in labels]
    out = pd.DataFrame({"f1": point, "ci_low": lo, "ci_high": hi, "support": support}, index=labels)
    out.loc["Macro-F1"] = [point.mean(), *np.quantile(macro_b, [alpha / 2, 1 - alpha / 2]), len(y_true)]
    out["support"] = out["support"].astype(int)
    return out.round(3)


# ---------------------------------------------------------------- 추론용 분류기 (tools.EventClassifier 인터페이스)
@dataclass
class TfidfLRClassifier:
    pipeline: object
    name: str = "tfidf_lr"

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba([prepare_text(t) for t in texts])

    def predict(self, text: str) -> tuple[str, float]:
        p = self.predict_proba([text])[0]
        i = int(p.argmax())
        return str(self.pipeline.classes_[i]), float(p[i])

    def save(self, out_dir: Path, extra: dict | None = None) -> None:
        import joblib
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, out_dir / "model.joblib")
        _write_meta(out_dir, {"kind": "tfidf_lr", "labels": list(map(str, self.pipeline.classes_)), **(extra or {})})


class RobertaClassifier:
    """klue/roberta-base 미세조정 모델. 저장 폴더에는 save_pretrained 결과 + meta.json."""
    name = "klue_roberta"

    def __init__(self, model_dir: str | Path, device: str | None = None, max_length: int = 512):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.max_length = max_length

    def predict_proba(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok([prepare_text(t) for t in texts[i:i + batch_size]], truncation=True,
                           max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                out.append(self.torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.labels)))

    def predict(self, text: str) -> tuple[str, float]:
        p = self.predict_proba([text])[0]
        i = int(p.argmax())
        return self.labels[i], float(p[i])


def _write_meta(out_dir: Path, meta: dict) -> None:
    (Path(out_dir) / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_classifier(model_dir: str | Path):
    """models/classifier/<이름>/ 폴더를 읽어 EventClassifier 를 만든다 (meta.json 의 kind 로 구분)."""
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    if meta["kind"] == "tfidf_lr":
        import joblib
        return TfidfLRClassifier(joblib.load(model_dir / "model.joblib"))
    if meta["kind"] == "roberta":
        return RobertaClassifier(model_dir, max_length=int(meta.get("max_length", 512)))
    raise ValueError(f"알 수 없는 분류기 종류: {meta['kind']}")


__all__ = ["EVENTS", "LABELS", "OTHER", "MAX_CHARS", "mask_event_names", "prepare_text", "select_docs",
           "bootstrap_f1", "TfidfLRClassifier", "RobertaClassifier", "load_classifier"]
