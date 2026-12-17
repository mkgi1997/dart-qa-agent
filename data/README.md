# 데이터 배치

`DARTQA_DATA_DIR` 환경변수로 위치를 바꿀 수 있다 (Colab에서는 Drive 아래 권장).

| 경로 | 내용 | 커밋 여부 |
|---|---|---|
| `companies.csv` | 수집 대상 기업 목록 (선정 기준·근거 열 포함) | 커밋 (재현용 고정 목록) |
| `raw/dart_cache/` | OpenDART 원응답 캐시. 이어받기의 기준 | 제외 |
| `raw/dart_cache/_usage.json` | 날짜(KST)별 API 호출 수 | 제외 |
| `interim/corp_codes.csv` | 상장사 고유번호 | 제외 (스크립트로 재생성) |
| `interim/disclosures.csv` | 공시 목록 + 약지도 라벨 + 정정 표시 + 기간 분할 | 제외, 샘플만 공개 예정 |
| `interim/major_reports.csv` | 주요사항보고서 주요정보(DS005) + `amount_krw` | 제외, 샘플만 공개 예정 |
| `interim/doc_manifest.csv` | 원문 다운로드 대상과 상태(ok/missing) | 제외 |
| `external/` | KRX 시가총액 CSV 등 외부 입력 | 제외 |
| `qa/` | QA 평가셋(`qa_all/dev/eval.jsonl`), 검수표 `qa_review.csv`, 이벤트 건 표, 생성 보고서 | 커밋 (평가 재현용, 공개 공시 정보만 포함) |

## disclosures.csv 주요 열
- OpenDART list.json 원필드: `corp_code, corp_name, stock_code, corp_cls, report_nm, rcept_no, flr_nm, rcept_dt, rm`
- `pblntf_ty`: 조회한 공시유형 (B 주요사항보고, I 거래소공시)
- `label`: 제목 기반 약지도 라벨 (5개 이벤트 + 기타). **분류기 입력에는 제목을 넣지 않는다.**
- `is_correction`(제목에 [..정정]), `later_corrected`(비고 rm에 '정' = 이후 정정됨), `is_withdrawn`, `later_withdrawn`
- `is_subsidiary`: 자회사의 주요경영사항 (본사 결정이 아님 → QA 집계에서 제외 권장)
- `split`: train 2024-01~2025-06 / valid 2025-07~12 / test 2026-01~11 (rcept_dt 기준)
