"""경로·기간·키 설정.

경로는 하드코딩하지 않는다. 우선순위: 함수 인자 > 환경변수 > 저장소 기준 기본값.
- DART_API_KEY : OpenDART 인증키 (필수, 코드·노트북에 직접 쓰지 않는다)
- DARTQA_DATA_DIR : 데이터 루트 (Colab에서는 Google Drive 아래 폴더를 권장)
"""
from __future__ import annotations

import os
from pathlib import Path

# 저장소 루트 = src/dartqa/config.py 기준 두 단계 위
REPO_ROOT = Path(__file__).resolve().parents[2]

# 수집 기간 (인수인계 문서 확정 사항)
COLLECT_BEGIN = "20240101"
COLLECT_END = "20261130"

# 분류기 기간 분할 (rcept_dt 기준, 양 끝 포함)
SPLITS = {
    "train": ("20240101", "20250630"),
    "valid": ("20250701", "20251231"),
    "test": ("20260101", "20261130"),
}


def data_dir(override: str | os.PathLike | None = None) -> Path:
    p = Path(override or os.environ.get("DARTQA_DATA_DIR") or REPO_ROOT / "data")
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_api_key() -> str:
    key = os.environ.get("DART_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "환경변수 DART_API_KEY가 비어 있습니다. README의 'DART 인증키 설정'을 따라 설정하세요."
        )
    return key


def split_of(rcept_dt: str) -> str | None:
    """YYYYMMDD → train/valid/test. 범위 밖이면 None."""
    for name, (b, e) in SPLITS.items():
        if b <= rcept_dt <= e:
            return name
    return None
