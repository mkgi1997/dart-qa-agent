"""OpenDART API 클라이언트: 속도 제한, 재시도, 파일 캐시(중단 후 이어받기), 일일 한도 관리.

- 모든 응답은 요청 파라미터(인증키 제외)로 만든 파일명에 저장한다. 같은 요청은 다시 보내지 않는다.
- 파일은 임시 파일에 쓴 뒤 rename 하므로, 중간에 끊겨도 깨진 캐시가 남지 않는다.
- OpenDART 개인 키 한도(일 20,000건)를 넘지 않도록 KST 날짜별 호출 수를 기록한다.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

BASE_URL = "https://opendart.fss.or.kr/api/"
KST = timezone(timedelta(hours=9))
log = logging.getLogger(__name__)

# OpenDART 응답 상태 코드 (개발가이드 기준)
OK = "000"
NO_DATA = "013"           # 조회된 데이터 없음 → 정상 결과로 캐시
FILE_MISSING = "014"      # 파일이 존재하지 않음 (원문 없음) → 표시 파일로 캐시
LIMIT = "020"             # 요청 제한 초과
AUTH_ERRORS = {"010", "011", "012", "901"}  # 미등록 키, 사용 불가 키, 비허용 IP, 키 만료
RETRYABLE = {"800", "900"}  # 시스템 점검, 정의되지 않은 오류


class DartError(RuntimeError):
    def __init__(self, status: str, message: str):
        super().__init__(f"[{status}] {message}")
        self.status, self.message = status, message


class DailyLimitReached(DartError):
    """일일 한도에 닿음. 캐시가 남아 있으니 다음 날 같은 명령으로 이어서 실행하면 된다."""


class AuthError(DartError):
    pass


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class DartClient:
    def __init__(
        self,
        api_key: str,
        cache_dir: str | os.PathLike,
        min_interval: float = 0.15,
        daily_limit: int = 19_000,
        max_retries: int = 5,
        timeout: float = 30.0,
        session: requests.Session | None = None,
    ):
        self.api_key = api_key
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self.daily_limit = daily_limit
        self.max_retries = max_retries
        self.timeout = timeout
        self.session = session or requests.Session()
        self._last_call = 0.0
        self._usage_path = self.cache_dir / "_usage.json"
        self.network_calls = 0  # 이번 실행에서 실제로 보낸 요청 수
        self.cache_hits = 0

    # ---------- 일일 사용량 ----------
    def _today(self) -> str:
        return datetime.now(KST).strftime("%Y%m%d")

    def _load_usage(self) -> dict[str, int]:
        if self._usage_path.exists():
            try:
                return json.loads(self._usage_path.read_text())
            except json.JSONDecodeError:
                return {}
        return {}

    def used_today(self) -> int:
        return self._load_usage().get(self._today(), 0)

    def _count_call(self) -> None:
        usage = self._load_usage()
        today = self._today()
        usage[today] = usage.get(today, 0) + 1
        _atomic_write(self._usage_path, json.dumps(usage).encode())
        self.network_calls += 1

    # ---------- 캐시 경로 ----------
    def cache_path(self, endpoint: str, params: dict[str, Any], suffix: str) -> Path:
        stem = endpoint.rsplit(".", 1)[0]
        name = "_".join(f"{k}-{params[k]}" for k in sorted(params)) or "all"
        return self.cache_dir / stem / f"{name}{suffix}"

    # ---------- 저수준 요청 ----------
    def _request(self, endpoint: str, params: dict[str, Any]) -> requests.Response:
        if self.used_today() >= self.daily_limit:
            raise DailyLimitReached(LIMIT, f"오늘 사용량이 설정 한도({self.daily_limit})에 닿았습니다.")
        full = {"crtfc_key": self.api_key, **params}
        delay = 2.0
        for attempt in range(1, self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                resp = self.session.get(BASE_URL + endpoint, params=full, timeout=self.timeout)
                self._count_call()
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise requests.HTTPError(f"HTTP {resp.status_code}")
                resp.raise_for_status()
                return resp
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
                if attempt == self.max_retries:
                    raise
                log.warning("%s 재시도 %d/%d (%s), %.0f초 대기", endpoint, attempt, self.max_retries, e, delay)
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")

    @staticmethod
    def _raise_for_status(status: str, message: str) -> None:
        if status == LIMIT:
            raise DailyLimitReached(status, message)
        if status in AUTH_ERRORS:
            raise AuthError(status, message)
        raise DartError(status, message)

    # ---------- JSON API ----------
    def get_json(self, endpoint: str, params: dict[str, Any]) -> dict:
        """JSON 응답을 캐시와 함께 반환. status 000/013 만 캐시한다."""
        path = self.cache_path(endpoint, params, ".json")
        if path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text(encoding="utf-8"))
        for attempt in range(1, self.max_retries + 1):
            data = self._request(endpoint, params).json()
            status = str(data.get("status", ""))
            if status in (OK, NO_DATA):
                _atomic_write(path, json.dumps(data, ensure_ascii=False).encode("utf-8"))
                return data
            if status in RETRYABLE and attempt < self.max_retries:
                time.sleep(10 * attempt)
                continue
            self._raise_for_status(status, data.get("message", ""))
        raise RuntimeError("unreachable")

    # ---------- ZIP 응답 (corpCode.xml, document.xml) ----------
    def get_zip(self, endpoint: str, params: dict[str, Any]) -> Path | None:
        """ZIP 파일 경로를 반환. 원문이 없으면(014) None 을 반환하고 .missing 표시를 남긴다."""
        path = self.cache_path(endpoint, params, ".zip")
        missing = path.with_suffix(".missing")
        if path.exists():
            self.cache_hits += 1
            return path
        if missing.exists():
            self.cache_hits += 1
            return None
        for attempt in range(1, self.max_retries + 1):
            body = self._request(endpoint, params).content
            if body[:2] == b"PK":
                _atomic_write(path, body)
                return path
            status, message = _parse_error_body(body)
            if status == FILE_MISSING:
                _atomic_write(missing, message.encode("utf-8"))
                return None
            if status in RETRYABLE and attempt < self.max_retries:
                time.sleep(10 * attempt)
                continue
            self._raise_for_status(status, message)
        raise RuntimeError("unreachable")


def _parse_error_body(body: bytes) -> tuple[str, str]:
    """ZIP 대신 온 오류 응답(XML 또는 JSON)에서 status, message 추출."""
    text = body.decode("utf-8", errors="replace").strip()
    if text.startswith("{"):
        try:
            d = json.loads(text)
            return str(d.get("status", "")), str(d.get("message", ""))
        except json.JSONDecodeError:
            pass
    import re

    s = re.search(r"<status>\s*(\d+)\s*</status>", text)
    m = re.search(r"<message>(.*?)</message>", text, re.S)
    return (s.group(1) if s else "???"), (m.group(1).strip() if m else text[:200])
