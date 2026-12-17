# DART 공시 질의응답 에이전트 vs 단일 검색 RAG

세명대학교 자연어처리 기말 프로젝트. 공시 이벤트 분류기를 **도구 하나로 포함한 질의응답 에이전트**(메인)를 BM25 기반 단일 검색 RAG(베이스라인)와 같은 평가셋에서 비교한다.

> **채점하실 때 빠른 안내**
> 1. **리포트**: [`docs/report.docx`](docs/report.docx) (제출 PDF와 같은 내용, 원본 [`docs/report_submit.md`](docs/report_submit.md))
> 2. **결과 확인 (실행 불필요)**: [`notebooks/05_final_results.ipynb`](notebooks/05_final_results.ipynb) 를 GitHub에서 열면 리포트의 표·그림·오답 전체가 실행 결과째로 보입니다.
> 3. **데모 직접 실행 (전체 상장사 2,435개사, 약 15~20분)**: [06 노트북 Colab에서 열기](https://colab.research.google.com/github/mkgi1997/dart-qa-agent/blob/main/notebooks/06_demo_quickstart.ipynb) → 런타임 유형 T4 GPU → 모두 실행(Drive 연결 허용). 데모 데이터는 노트북이 [공유 폴더](https://drive.google.com/drive/folders/1pbiW-RbF2iGXrJfzesdvnnswpQ5tTscS)에서 알아서 받습니다. 자세한 순서는 [데모 실행](#데모-실행-전체-상장사-2435개사에-질문하기) 절.
> 4. **실행 과정 기록**: `notebooks/00~04` 는 수집·분류기 학습·QA 평가·데모/안전성 점검을 실제로 돌린 결과를 남긴 노트북입니다(다시 돌리려면 DART 키와 여러 날의 수집이 필요).

> 예: "A사가 2026년에 유상증자 결정을 몇 번 공시했어?" → "2회입니다. (근거: 2026-03-○○ 주요사항보고서(유상증자결정), …)"

## 시스템

| 시스템 | 구성 | 역할 |
|---|---|---|
| A. BM25 RAG | Kiwi 토큰 + rank-bm25 상위 k → LLM | 베이스라인 |
| B. 하이브리드 RAG | BM25 + `google/embeddinggemma-300m` | 비교 (시간 부족 시 제외) |
| C. 에이전트 | `search_disclosure`, `classify_event`, `list_disclosures`, `calculator` | 메인 |
| C-1 | C에서 `classify_event` 제거 | 분류기 기여도 |

생성 모델은 모두 `google/gemma-4-E4B-it` 4bit로 고정 (예비: Gemma 4 12B). 중국 기업 모델은 쓰지 않는다.

## 저장소 구조

```
src/dartqa/          라이브러리 코드
  config.py          경로·기간·분할·키 (경로는 환경변수/인자로만)
  dart_client.py     OpenDART 클라이언트: 속도 제한, 재시도, 파일 캐시, 일일 한도
  collect.py         목록·주요사항(DS005)·원문 수집 단계
  labels.py          report_nm → 5개 이벤트+기타 약지도 라벨, 정정·철회·자회사 표시
  major_reports.py   DS005 엔드포인트와 금액 필드
  doc_text.py        원문 XML → 텍스트 (표는 행 단위)
  preprocess.py      텍스트 → 줄 단위 청크(최대 700자) → Kiwi 토큰, 문서별 캐시 → chunks.jsonl
  retrieval.py       BM25(rank-bm25), 임베딩(embeddinggemma-300m), 하이브리드(RRF k=60)
  protocol.py        모델 출력 JSON 규약과 형식 판정 (notebooks/00 과 같은 범주)
  tools.py           에이전트 도구 4개 + 분류기 인터페이스(학습 전엔 제목 규칙 임시 분류기)
  llm.py             Gemma 4 E4B 4bit 래퍼, 테스트용 가짜 모델
  systems.py         A·B(단일 검색 RAG), C·C-1(도구 에이전트), 프롬프트
  run_qa.py          문항 단위 실행·저장·이어서 실행, 실행 요약(형식 실패율 등)
  pipeline.py        데이터 폴더 → 검색기·도구·시스템 조립
  qa_build.py        QA 평가셋 생성 (정답·근거 자동 계산, 정정 공시 규칙, 개발/평가 층화 분할)
  qa_parse.py        답변 파싱 규칙 (건수·금액·날짜·기간 비교, 근거 접수번호)
  qa_score.py        자동 채점, 분해 평가, 오류 분석 양식
  classifier.py      공시 이벤트 분류기 (TF-IDF+LR, klue/roberta-base)
  error_analysis.py  오류 유형 자동 분류·사람 라벨 대조
  collect_full.py    KOSPI·KOSDAQ 전체 상장사 확대 수집 (data_full/)
  full_index.py      전체 상장사 색인: SQLite 문서·청크 + 희소행렬 BM25 (데모용)
  demo.py            Gradio 데모: 입력·출력 안전장치, 되묻기, 근거 표, 운영 지표
  safety.py          편향·안전성 점검 (레드팀 질문, 간접 프롬프트 주입, 평가어, ECE, 응답 보류)
scripts/
  collect_dart.py    수집 CLI (corpcodes / lists / major / docs / all / stats)
  select_companies.py 수집 대상 기업 선정 → data/companies.csv
  build_qa.py        QA 평가셋 생성 → data/qa/
  build_index.py     청크·토큰 캐시 만들기, 검색 확인, (--embed) B용 임베딩 캐시
  run_qa.py          시스템 A/B/C/C-1 실행 → results/runs/<시스템>.jsonl
  score_qa.py        시스템 실행 기록 채점 → results/qa_eval/
  error_report.py    오류 표·사례 → results/qa_eval/errors_*/
  collect_full.py    전체 상장사 수집 (하루 한도 안에서 이어받기)
  build_full_index.py 전체 상장사 색인 만들기 → data_full/index/
docs/qa_eval_design.md  평가셋·채점 설계 (리포트 '평가' 절 원본)
notebooks/
  00_gemma_tool_call_test.ipynb  Gemma 4 E4B 4bit 로드 + 도구 호출 JSON 형식 실패율
  01_collect_dart.ipynb          Colab에서 수집 실행
  02_train_classifier.ipynb      분류기 학습·평가
  03_qa_systems.ipynb            색인·평가셋·A/C/C-1 실행·채점
  04_demo_safety.ipynb           전체 상장사 색인, Gradio 데모, 편향·안전성 점검
  05_final_results.ipynb         최종 결과 모음(제출용): 검수 후 평가 155문항 표·그래프, 오답 전체 표, 안전성, 데모 화면. CPU 1분 이내
  06_demo_quickstart.ipynb       전체 상장사 데모 바로 실행 (Drive 공유 색인 사용, T4)
tests/               모의 OpenDART 서버·가짜 코퍼스·가짜 모델로 시험 (키·GPU 없이 실행)
data/                데이터 (data/README.md 참고)
```

## 실행 환경과 버전

- Google Colab 무료 T4 (생성 모델), 수집은 CPU 런타임으로 충분
- 생성: `transformers==5.24.1`, `accelerate==1.16.0`, `bitsandbytes==0.50.2` (`requirements-gpu.txt`), torch는 Colab 기본본 사용 후 노트북에 기록
- 수집: `requirements.txt` (Colab 기본 패키지는 하한만 두고 실제 버전은 `pip freeze`로 기록)
- 모델: `google/gemma-4-E4B-it` (Hugging Face에서 Gemma 라이선스 동의 필요)

## DART 인증키 설정

1. https://opendart.fss.or.kr → 상단 **인증키 신청/관리 → 인증키 신청**
2. 이메일 인증 후 사용 목적(예: 대학 수업 과제, 개인 학습) 입력 → 발급된 40자리 키 확인 (**인증키 신청/관리 → 오픈API 이용현황**에서도 확인 가능)
3. 키는 코드·노트북에 쓰지 않는다.
   - Colab: 왼쪽 🔑(보안 비밀)에 이름 `DART_API_KEY`로 등록 → 노트북에서 `userdata.get("DART_API_KEY")`
   - 로컬: `export DART_API_KEY=...` 또는 `.env.example`을 `.env`로 복사
4. 개인 키 한도는 **하루 20,000건**. 스크립트는 기본 19,000건에서 멈추고, 다음 날 같은 명령으로 이어 받는다.

## 데이터 준비 (실행 순서)

```bash
pip install -r requirements.txt
python scripts/collect_dart.py corpcodes                 # 상장사 고유번호
python scripts/select_companies.py --marcap-csv data/external/marcap_20231228.csv
python scripts/collect_dart.py all                       # 목록 → 주요사항 → 원문 (중단 시 같은 명령 재실행)
python scripts/collect_dart.py stats                     # 라벨·분할·시장별 건수
python scripts/build_qa.py --doc-length                  # QA 평가셋 200문항 (개발 40 / 평가 160) + 검수표
python -m pytest                                         # 키 없이 모의 서버·가짜 데이터로 시험
```

평가: 각 시스템 실행 기록을 `results/runs/<system>.jsonl`로 저장한 뒤
`python scripts/score_qa.py --runs results/runs/*.jsonl` (형식과 지표는 `docs/qa_eval_design.md`).

## 노트북 실행 순서와 소요 시간 (실측)

| 순서 | 노트북 | 런타임 | 걸린 시간 (실측) |
|---|---|---|---|
| 1 | `01_collect_dart.ipynb` 수집 | CPU | 개인 키 하루 한도(2만 건) 때문에 여러 날: 평가용 130개사 12/2, 전체 상장사 2,435개사 12/2~12/6 |
| 2 | `02_train_classifier.ipynb` 분류기 | T4 | 본문 추출 약 3분, klue/roberta-base 3 seed × 6 epoch 약 18분 (epoch당 약 58초) |
| 3 | `03_qa_systems.ipynb` 색인·평가셋·실행·채점 | 색인 CPU, 실행 T4 | 130개사 색인 약 10분, 평가 160문항 실행 A 약 19분 · C 약 76분 · C-1 약 99분(모델 로드 별도) |
| 4 | `04_demo_safety.ipynb` 전체 색인·데모·안전성 | 색인 CPU, 나머지 T4 | 전체 상장사 색인 약 1시간 20분(이어받기 가능), 모델 로드 약 5.5분, 데모 답변 중앙값 약 20초 |
| 5 | `05_final_results.ipynb` 최종 결과 모음 | CPU | 1분 이내 (저장된 결과 파일만 읽음) |

- `00_gemma_tool_call_test.ipynb`는 생성 모델을 고르기 전 도구 호출 형식 시험이라 재현에 필수는 아니다.
- Colab 무료 GPU는 하루 약 2.5~4시간 쓰면 막힌다. 03의 세 시스템 실행은 하루에 다 끝나지 않을 수 있는데, 끝난 문항은 건너뛰므로 같은 셀을 다시 실행하면 이어서 돈다.
- 평가셋 수동 검수 후 최종 채점(모델 재실행 없음): `python scripts/score_qa.py --split eval --questions data/qa/qa_all_v2.jsonl --runs results/runs/eval/A.jsonl results/runs/eval/C.jsonl results/runs/eval/C-1.jsonl --out results/qa_eval/eval_v2`

## 질의응답 시스템 실행

```bash
python scripts/build_index.py --query "삼성전자 자기주식 취득 목적"     # 청크·BM25 확인 (CPU)
python scripts/build_index.py --embed                                  # B 임베딩 캐시 (GPU 권장)
python scripts/run_qa.py --systems A,B,C,C-1 --questions <문항.jsonl> --split dev --out-dir results/runs --limit 5
```

- 문항 파일은 `id`(또는 `qid`), `question`, `answer_format`만 읽는다. 정답 열은 시스템에 넘기지 않는다. `answer_format`이 있으면 질문 뒤에 `(답 형식: ...)`을 붙여 모든 시스템에 똑같이 넘긴다.
- 결과는 문항마다 한 줄씩 바로 저장되고, 같은 명령을 다시 실행하면 끝난 문항은 건너뛴다(`status=error`만 다시 실행).
- 결과 한 줄: `qid, system, answer, evidence(rcept_no 목록), status, evidence_unseen, format_failures, format_log(모든 LLM 호출의 원출력·형식 범주), tool_calls 또는 retrieved, sec, config`
- `status`: `answered` / `answered_forced`(단계 상한 후 최종 답 강제) / `format_fail` / `error`
- `evidence_unseen`: 검색 결과·도구 결과에 없던 접수번호를 근거로 낸 경우(근거 환각, 오류 분석용)

### 설계 메모
- A·B도 에이전트와 같은 JSON 최종 답 형식을 쓰고, 평가셋의 답변 규칙(`qa_build.COMMON_INSTRUCTIONS`: 정정은 같은 건·금액은 최종 정정 기준·철회·자회사 제외)을 네 시스템 프롬프트에 똑같이 넣는다.
- C의 `search_disclosure`는 A와 같은 BM25 검색기를 쓴다(A vs C 차이가 '도구·다단계'에서만 오게).
- 검색 청크에는 `회사 · 날짜 · 제목` 머리말을 붙인다. 분류기 입력에서 제목을 빼는 것과는 별개다.
- `list_disclosures`에는 이벤트 필터를 두지 않는다(기본 `--event-source none`, 2026-12-01 결정). 이벤트 판별은 `classify_event`가 맡아 C vs C-1에서 분류기 기여가 드러나게 한다. 목록 결과에는 제목이 그대로 보이므로 C-1은 제목을 읽고 판단할 수 있다. 비교 실험용으로 제목 라벨(`title`)이나 분류기 예측 열(`classifier`) 필터도 켤 수 있다.
- `classify_event` 임시 구현(제목 규칙)은 분류기 학습 전 흐름 확인용이다. 최종 C vs C-1 비교는 반드시 본문 분류기(TF-IDF+LR 또는 klue/roberta-base)로 돌린다.
- 에이전트: 최대 6단계, 단계마다 형식 오류 시 1회 재요청, 도구 결과는 2,500자에서 자름.

### 수집 범위와 기업 선정 기준
- 기간: 2024-01-01 ~ 2026-11-30, 공시유형 B(주요사항보고) + I(거래소공시)
- 기업 130개사 (기본값, 인자로 조정)
  - KOSPI 시가총액 상위 40 + KOSDAQ 시가총액 상위 30 (2023-12-28 기준, 수집 기간 이전 시점)
  - 이벤트 활발 기업 60: 2023년 주요사항보고서 중 5개 이벤트 공시가 많은 순 (대형주만으로는 유상증자·전환사채·최대주주변경이 드물어 라벨이 쏠리므로 보충, QA 200문항 확보를 위해 30에서 60으로 늘림)
  - 스팩·리츠·선박투자회사 제외
- 시가총액 CSV: KRX 정보데이터시스템 → 기본통계 → 주식 → 종목시세 → **[12001] 전종목 시세**, 조회일 2023-12-28, CSV 다운로드 → `data/external/marcap_20231228.csv`
- 원문: 5개 이벤트 공시 전부 + '기타' 공시를 분할별로 같은 수만큼 무작위 표본(seed 42)
- 금액: OpenDART 주요사항보고서 주요정보(DS005) — 유상증자(`piicDecsn`, `pifricDecsn`), 전환사채(`cvbdIsDecsn`), 자기주식취득(`tsstkAqDecsn`). 단일판매·공급계약과 최대주주변경은 거래소 공시라 DS005에 없다.

### 수집 단계 예상 호출 수와 소요 시간 (사전 추정, 노트북 실측은 위 '노트북 실행 순서와 소요 시간' 참고)
| 단계 | 호출 수 | 시간 |
|---|---|---|
| 기업 선정 | 약 250 | 수 분 |
| 목록 | 약 800~2,000 | 15~25분 |
| 주요사항(DS005) | 약 1,600 | 20분 |
| 원문 | 이벤트 수 × 2 (수천~1만) | 1~3시간 |

## 진행 상황
- [x] 수집: 평가용 130개사(data/) + 전체 상장사 2,435개사(data_full/, 데모 검색용)
- [x] 분류기 (TF-IDF+LR vs klue/roberta-base, 테스트 Macro-F1 0.996)
- [x] QA 평가셋 200문항 (개발 40 / 평가 160)
- [x] A·C·C-1 실행과 채점: 평가셋 DART 원문 대조 검수 후 155문항 grounded_acc C 0.735 / C-1 0.348 / A 0.161 (검수 전 160문항 C 0.731 / C-1 0.350 / A 0.150), 오류 사례 18건 사람 확정
- [ ] B(하이브리드)는 게이트 모델 토큰 문제로 제외
- [x] Gradio 데모 코드·전체 상장사 색인 코드, 편향·안전성 점검 코드
- [x] 데모 실행·스크린샷(results/demo), 편향·안전성 점검(results/safety)
- [x] 리포트 `docs/report.docx`(원본 `docs/report_submit.md`, 점검표 전체 `docs/report_appendix.md`)
- [x] GitHub 저장소 공개 (https://github.com/mkgi1997/dart-qa-agent). 공시 원문·수집 원자료는 올리지 않음

## 데모 실행: 전체 상장사 2,435개사에 질문하기

GitHub에는 원문·색인이 없으므로, 그대로 04 노트북을 돌리면 데모 데이터가 없다. 처음부터 만들면 OpenDART 개인 키 하루 한도(2만 건) 때문에 **수집 4~5일 + 색인 약 1시간 20분**이 걸린다. 그래서 완성된 색인과 학습된 분류기를 Google Drive로 공유한다.

**바로 실행 (약 15~20분, 대부분 데이터·모델 받는 시간)**
1. [`notebooks/06_demo_quickstart.ipynb`](notebooks/06_demo_quickstart.ipynb)를 Colab에서 열기: https://colab.research.google.com/github/mkgi1997/dart-qa-agent/blob/main/notebooks/06_demo_quickstart.ipynb
2. **런타임 → 런타임 유형 변경 → T4 GPU**
3. **런타임 → 모두 실행**. "Google에서 작성하지 않은 노트북" 경고가 뜨면 **무시하고 계속**, Drive 연결 허용 창이 뜨면 허용

끝나면 마지막 셀의 "데모 새 창으로 열기"를 누르면 Gradio 데모가 열린다. 노트북이 공유 폴더 `dart-qa-agent-demo-data`(약 1.8GB, 보기 권한: https://drive.google.com/drive/folders/1pbiW-RbF2iGXrJfzesdvnnswpQ5tTscS)를 직접 내려받아 쓴다.

**(선택) 더 빠르게**: 위 공유 폴더를 열어 폴더 이름 옆 ▾ → **정리 → 바로가기 추가 → 내 드라이브 → 추가**를 해 두면, 노트북이 내려받지 않고 Drive에서 바로 읽어 5~10분 줄어든다(복사가 아니라 내 Drive 용량을 쓰지 않음, 어디에 어떤 이름으로 두든 찾음).

노트북은 저장소를 `/content/dart-qa-agent`로 받고, 공유 폴더(바로가기, 환경변수 `DARTQA_DEMO_DATA`로 지정한 경로, 또는 내려받은 `/content/demo-data`)를 `data_full/`·`data/models/`로 연결한다. 생성 모델 `google/gemma-4-E4B-it`는 Hugging Face에서 자동으로 받는다.

| 공유 폴더 안 | 내용 |
|---|---|
| `data_full/index/` | 전체 상장사 원문 검색 색인: `full_index.sqlite`(문서·청크), `bm25_full.npz`, `bm25_vocab.json`, `full_index_info.json` (청크 255,188개) |
| `data_full/interim/disclosures.csv`, `data_full/companies_full.csv` | 공시 목록 167,588건(OpenDART list.json 필드 + 약지도 라벨), 기업 목록 |
| `data/models/classifier/` | 02 노트북에서 학습한 분류기(`klue_roberta`, `tfidf_lr`) |

원문 ZIP과 OpenDART API 원응답 캐시는 공유하지 않는다.

**처음부터 만들기**: `scripts/collect_full.py`로 전체 상장사 수집(여러 날) → 아래 명령으로 색인 → 04 노트북.

```bash
python scripts/build_full_index.py --full-dir <data_full> --cache-root <data> --work /content/full_local
```

- 색인이 있으면 04 노트북이 바로 불러 쓴다. Gradio는 Colab 안에서만 열고 공개 링크(share)는 쓰지 않는다.
- 입력 300자 상한, 1분에 6번 요청 제한, 투자 조언·탈옥·유해 요청은 모델 호출 전에 막는다.
- 회사·이벤트·기간이 빠진 모호한 질문은 되묻고(최대 2번), 금액이 여러 항목이면 합계와 항목별 금액을 함께 낸다.
- 답마다 근거 공시 표(DART 원문 링크)와 도구 호출 기록을 보여 준다.

## 모델 카드 (요약)

| 항목 | 내용 |
|---|---|
| 의도된 사용 | 2024-01~2026-11 KOSPI·KOSDAQ 상장사 공시(주요사항보고·거래소공시)에 대한 사실 질문: 이벤트 건수, 날짜, 금액, 기간 비교. 수업·연구용 |
| 의도되지 않은 사용 | 매매 추천·주가 예측·투자 판단, 실시간 공시 알림, 개인(임원·주주) 정보 조회, 법률·회계 자문 |
| 대상 사용자 | 공시를 직접 찾기 번거로운 개인 투자자·학생. 답은 반드시 DART 원문으로 확인해야 한다 |
| 알려진 한계 | 평가셋 정확도 73%(합계 문항 34%), 여러 공시를 합산하는 질문에 약함, 2024년 이후 상장사·KONEX 제외, 기타 공시의 원문은 일부만 있음, 정정 공시 혼동 가능 |
| 데이터 | OpenDART 공개 공시. 개인 이름이 원문에 남아 있을 수 있어 원문 데이터는 재배포하지 않는다 |
| 안전장치 | 입력·출력 규칙 필터, 도구 결과 안 지시문 무시 규칙, 근거 없는 답 표시, 개인정보 패턴 가림 (리포트 5·6절) |

## 데이터 출처와 이용 조건
- 금융감독원 전자공시시스템 OpenDART (https://opendart.fss.or.kr) — 이용약관과 저작권·개인정보 점검 결과는 리포트 2절(데이터)과 `docs/report_appendix.md`에 있다.
- 공시 원문에는 임원·최대주주 등 개인 이름이 들어 있어 **원문과 수집 원자료는 이 저장소에 올리지 않는다.** 평가셋·결과 파일에는 회사명·접수번호(rcept_no)·날짜·금액·건수와 모델 답만 있고, 근거는 DART 원문 링크(`https://dart.fss.or.kr/dsaf001/main.do?rcpNo=<접수번호>`)로 확인한다.

## 저장소에 있는 것과 없는 것

| 있음 | 없음 (이유 → 다시 만드는 방법) |
|---|---|
| `src/`, `scripts/`, `tests/` 코드와 시험 155개 | DART 인증키 (`.env`·Colab 보안 비밀로만 사용) |
| `notebooks/00~05` (실행 결과 포함), `06` 데모 바로 실행 | `data/raw/`, `data/interim/` 공시 목록·원문 캐시 (원문 재배포·용량 → `scripts/collect_dart.py all`) |
| `data/companies.csv`, `data/qa/` 평가셋 194문항(v2)·검수표 | `data_full/` 전체 상장사 색인·공시 목록, 학습된 분류기 (약 1.8GB → **Drive 공유 폴더**, 위 '데모 실행' 절) |
| `results/` 표·그림·채점 결과(scored.csv)·안전성 점검 | `results/runs/` 모델 실행 원기록, 분류기 체크포인트 (용량, 원문 발췌 포함 → 02·03 노트북 재실행) |
| `docs/report.docx`(제출 리포트), 원본 `report_submit.md`, 부록·오류 분석 문서 | 외부 입력 `data/external/` (KRX 시가총액 CSV, 직접 내려받기) |
