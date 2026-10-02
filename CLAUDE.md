# CLAUDE.md

## 목적
정보보호 정책제안 공모전용 실험 프로젝트.
얼굴 합성데이터의 안전성 검사에 쓰이는 외형 지표(SSIM·LPIPS)만으로는 원본 인물의 신원 유출을 놓칠 수 있음을 보이고,
얼굴인식 임베딩의 코사인 유사도("신원 유사도")를 검사 항목으로 추가해야 함을 실험으로 입증한다.

## 실험
1. **Yale Face / Extended Yale B 조건별 비교** — 조명·표정 등 조건 변화에 따른 SSIM·LPIPS와 신원 유사도의 반응 차이
2. **LFW 신원 임계값** — 동일인/타인 쌍으로 FAR 0.01% 기준 신원 임계값과 AUC 산출
3. **IDiff-Face 합성 × FFHQ 원본 최근접 검색** — 합성 얼굴마다 원본에서 신원 임베딩 기준 최근접 이웃을 찾아 유출 쌍 탐지
4. **유출 쌍에 외형 지표 적용** — ③에서 찾은 유출 쌍에 안내서 방식 SSIM·LPIPS 임계값을 적용해 외형 지표가 놓치는 비율 확인

## 폴더 구조
- `src/` — 공통 기능 모듈 (임베딩 추출, 지표 계산, 검색 등)
- `notebooks/` — 실험별 노트북 (실험 하나당 노트북 하나)
- `data/` — 원본·합성 이미지 (커밋 금지)
- `emb/` — 추출한 임베딩 (커밋 금지)
- `results/` — 실험 결과 (커밋 금지)

## Colab 환경 메모
- Colab은 **예고 없이 CUDA 버전이 바뀐다.** 2026-10-01: Python 3.13, CUDA 12.8 / 2026-10-02: CUDA 13.0, cuDNN 9.27. GPU는 Tesla T4.
- `onnxruntime-gpu`는 `requirements.txt`에 넣지 않고 `setup_colab.sh`가 **torch의 CUDA 주 버전에 맞춰** 설치한다.
  CUDA 12 → `1.22.0`, CUDA 13 → `1.30.0`, 그 외 → 경고 후 중단 (새 버전이 나오면 맞는 조합을 확인해 추가).
  설치 전에 CPU용 `onnxruntime`과 기존 `onnxruntime-gpu`를 모두 지운다 (insightface 설치 시 CPU판이 함께 깔려 충돌).
- CUDA 실행 옵션 `{"cudnn_conv_algo_search": "DEFAULT"}`를 반드시 쓴다 (`src/face.py`의 `PROVIDERS`).
  없으면 CUDA 13 + 1.30에서 인식 모델 Conv_19가 `CUDNN_FE failure 8: HEURISTIC_QUERY_FAILED`로 CPU로 넘어간다.
  CUDA 12 + 1.22를 CUDA 13 환경에 쓰면 검출 모델이 cuDNN 오류로 CPU로 넘어간다.
- **CPU로 '몰래' 넘어가는 문제**: 준비 직후 설정만 보면 CUDA로 보여도 첫 추론에서 CPU로 바뀔 수 있다.
  그래서 `face.load_app()`은 시험 추론 '후' 모든 모델의 실행기를 확인하고, 하나라도 CPU면 오류로 멈춘다. `check_env.py`도 추론 후 5개 모델을 확인한다.
- onnxruntime(insightface)을 쓰는 코드에서는 **torch를 먼저 import**해야 `CUDAExecutionProvider`가 정상 작동한다.
- 임베딩 메타(`*_timing.json`)에 실행 환경(torch CUDA, cuDNN, onnxruntime, CUDA 옵션)을 기록한다.
  환경이 바뀐 뒤 기존 임베딩과 섞어 쓸 때는 일관성 확인(같은 사진 재임베딩, 코사인 최소 0.999 이상)을 먼저 한다 (02b 셀 1-1 참고).
- **CPU 모드** (Colab 무료 GPU 사용량 한도 등으로 GPU에 연결할 수 없을 때, 2026-10-02 도입):
  `setup_colab.sh`가 GPU가 없으면 CPU용 `onnxruntime`을 설치하고, `check_env.py`는 "GPU 없음 → CPU 모드로 진행"을 출력하며 실패로 보지 않는다.
  코드에서는 `face.load_app(allow_cpu=True)`로 불러온다 (CPU 스레드 = `os.cpu_count()`). `search.py`·`metrics.py`의 torch 장치는 자동 선택.
  CPU로 만든 임베딩을 GPU 임베딩과 섞어 쓰기 전에 LFW 200장 일관성 확인(코사인 최소 0.999)을 한다 (03 셀 1-2).
  임베딩 메타에 `execution_device`(GPU/CPU)가 기록되며, CPU에서 잰 처리 시간은 GPU 시간과 비교할 수 없다고 표시한다.
  GPU가 **있는데** CPU로 몰래 넘어가는 경우는 여전히 오류로 멈춘다.
- pip 설치 후 나오는 protobuf 버전 충돌 경고는 쓰지 않는 패키지 관련이라 무시해도 된다.
- 환경 준비는 `notebooks/00_setup.ipynb` 실행 → 마지막 줄 "환경 OK" 확인 (`src/check_env.py`, 문제가 있으면 종료 코드 1).

## 규칙
- 실험 코드는 `docs/protocol.md`(실험 설계서)를 따른다. 설계와 다르게 구현해야 하면 먼저 사용자에게 묻고, 승인되면 설계서의 변경 기록에 남긴다.
- 데이터·임베딩·이미지(`*.npy`, `*.zip`, `*.jpg`, `*.png` 등)는 절대 커밋하지 않는다.
- 실행 환경은 Google Colab T4 GPU 기준으로 작성한다. 코드는 로컬에서 작성 후 GitHub를 통해 Colab으로 옮긴다.
- 공통 기능은 `src/` 모듈로 만들고, 실험은 `notebooks/`에 실험별 노트북으로 둔다.
- 난수 시드를 항상 고정한다.
- 사용자가 비전공자이므로 코드에 한국어 주석을 충분히 단다.
- 얼굴 이미지를 결과물에 저장하거나 출력할 때는 항상 사용자에게 먼저 확인한다.
- 그래프의 제목·범례·축 라벨 등 모든 글자는 `src/plotting.py`의 `label()` 헬퍼를 거친다 (나눔고딕에 없는 '−' 기호 깨짐 방지).
- 이 저장소 폴더 밖의 파일은 건드리지 않는다.
- **로컬 테스트는 저장소 안 `.venv`에서만, 전역 Python 설치 금지.**
  - 만들기: `python -m venv .venv` → `.venv/Scripts/python -m pip install -r requirements-local.txt` (`.venv`는 전역 패키지를 보지 않는 격리 환경)
  - pip·python은 항상 `.venv/Scripts/python -m pip ...`처럼 **.venv 경로를 직접** 써서 실행한다 (그냥 `pip`/`python`은 전역 Python을 가리킬 수 있음).
  - 모델 가중치 등 내려받는 파일은 홈 폴더가 아니라 `.venv` 안에 둔다 (예: `TORCH_HOME=.venv/torch_home`).
  - 셸 스크립트(`setup_colab.sh` 등)를 로컬에서 시험할 때는 복사본의 `pip`/`python` 호출을 가짜 스크립트의 절대 경로로 바꿔 실제 pip가 실행되지 않게 한다. `PIP_`로 시작하는 환경변수는 pip가 옵션으로 읽으므로 쓰지 않는다.
