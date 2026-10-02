# synthetic-face-identity-check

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
