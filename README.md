# synthetic-face-identity-check

## 통합 검사 도구 (프로토타입)

두 사진을 넣으면 외형 점수(SSIM, 1−LPIPS)와 신원 점수를 함께 계산해 3단계로 판정하고, HTML 보고서를 내려받는 시연용 화면이다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.txt
HOME="$PWD/.venv/home" TORCH_HOME="$PWD/.venv/torch_home" .venv/bin/python -m streamlit run tools/inspection_app.py
```

`HOME`과 `TORCH_HOME`을 지정하면 처음 실행할 때 내려받는 모델 가중치가 홈 폴더가 아니라 `.venv` 안에 저장된다. Windows에서는 `.venv/bin/python`을 `.venv/Scripts/python`으로 바꾼다. 테스트는 `.venv/bin/python -m pytest tests`로 실행한다.

- **기준값**: `config/inspection.json`에서 바꾼다. 신원 기본값은 한 쌍 비교가 1:1 기준, 폴더 검색이 검색 기준이다. 값이 `null`이면 판정하지 않는다.
- **판정**: SSIM 또는 1−LPIPS가 기준 이상이면 외형 기준 초과(실험 ④의 OR 규칙), 외형은 통과했는데 신원이 기준 이상이면 신원 기준 초과, 모두 기준 아래면 통과다. 얼굴을 찾지 못해 신원 점수가 없으면 통과로 처리하지 않고 판정 불가로 표시한다.
- **얼굴 사진**: 화면과 보고서에는 점수와 파일 이름만 나온다. 시연 사진은 `demo/` 폴더에 두면 커밋되지 않는다.

## 데이터 출처와 라이선스

이 저장소에는 데이터가 포함되어 있지 않습니다. 각 데이터는 아래 출처에서 받으며, 해당 라이선스와 이용 조건을 따릅니다.

| 데이터 | 받는 곳 | 라이선스 / 이용 조건 |
|---|---|---|
| Yale Face Database | Kaggle `olgabelitskaya/yale-face-database` | 연구 목적 이용, 논문·결과물에 인용 필수 |
| Extended Yale B | Kaggle `jensdhondt/extendedyaleb-cropped-full` | 연구 목적 이용, 논문·결과물에 인용 필수 |
| LFW (Labeled Faces in the Wild) | scikit-learn `fetch_lfw_pairs` (대체: Kaggle 미러) | 연구 목적 이용, 논문·결과물에 인용 필수 |
| FFHQ (128×128) | NVIDIA 공식 `thumbnails128x128.zip` (Hugging Face `nuwandaa/ffhq128` 경유, 실패 시 NVlabs/ffhq-dataset에서 수동) | CC BY-NC-SA 4.0 |
| IDiff-Face 합성 데이터 | 저자 배포처 | CC BY-NC-SA 4.0 (이용 승인 대기 중) |

## 데이터 보관과 삭제 (공모전 종료 후)

이 저장소에는 얼굴 이미지·임베딩·검토 결과를 커밋하지 않는다. 모두 Google Drive(`MyDrive/sfic/`)에만 있으며, 공모전 종료 후 아래를 삭제한다.

| 위치 | 내용 | 비고 |
|---|---|---|
| `sfic/results/03/review/` | 육안 검토 도구 `review.html`(얼굴 이미지 내장), 정답표 `review_key.csv`, 검토자 응답 CSV | 얼굴 이미지 포함. 검토자 외 공유 금지 |
| `sfic/emb/` | 얼굴 임베딩(`*_emb.npy`)과 메타(`*_meta.csv`, 얼굴 위치·추정 나이 포함) | 설계서 H절 |
| `sfic/archives/`, `sfic/ca-cpd25-synthetic-uniform-10050.zip` 바로가기 | 원본 데이터 보관본 | 각 데이터 라이선스 조건에 따름 |
| 검토자 PC | 내려받은 `review.html`과 결과 CSV | 검토자에게 삭제 요청 |
