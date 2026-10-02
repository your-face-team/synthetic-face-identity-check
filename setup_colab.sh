#!/bin/bash
# Colab 환경 설치 스크립트
# 사용법: 저장소 폴더에서 `bash setup_colab.sh`
set -e  # 중간에 명령이 실패하면 바로 멈춤

# 이 스크립트가 있는 폴더(저장소 최상위)로 이동
cd "$(dirname "$0")"

echo "[1/5] 필요한 패키지 설치 중..."
# 설치 후 protobuf 버전 충돌 경고가 나올 수 있으나, 이 프로젝트에서 쓰지 않는 패키지라 무시해도 됨
# (onnxruntime은 GPU 유무와 CUDA 버전에 맞춰 아래 [4/5]에서 따로 설치)
pip install -q -r requirements.txt

echo "[2/5] GPU와 CUDA 버전 확인 중..."
HAS_GPU=$(python -c "import torch; print(int(torch.cuda.is_available()))")
if [ "$HAS_GPU" = "1" ]; then
  # GPU 모드: Colab은 예고 없이 CUDA 버전이 바뀔 수 있으므로, torch의 CUDA 주 버전에 맞는 onnxruntime-gpu를 고른다
  CUDA_VER=$(python -c "import torch; print(torch.version.cuda or '')")
  CUDA_MAJOR=${CUDA_VER%%.*}
  echo "      GPU 모드 (torch CUDA 버전: ${CUDA_VER:-없음})"
  case "$CUDA_MAJOR" in
    12) ORT_PKG="onnxruntime-gpu==1.22.0" ;;  # CUDA 12용 (2026-10-01 확인)
    13) ORT_PKG="onnxruntime-gpu==1.30.0" ;;  # CUDA 13용 (2026-10-02 확인)
    *)
      echo "[중단] 지원하지 않는 CUDA 버전입니다: '${CUDA_VER}'"
      echo "  - 새 CUDA 버전이면 맞는 onnxruntime-gpu 버전을 확인해 setup_colab.sh에 추가해야 합니다. 이 메시지를 알려주세요."
      exit 1
      ;;
  esac
else
  # CPU 모드: Colab GPU 사용량 한도 등으로 GPU에 연결할 수 없을 때. 결과는 같지만 처리 시간이 훨씬 길다
  echo "      GPU 없음 → CPU 모드로 설치합니다 (얼굴 처리 속도가 GPU보다 훨씬 느림)"
  ORT_PKG="onnxruntime"
fi

echo "[3/5] onnxruntime 정리 중..."
# insightface 설치 과정에서 CPU용 onnxruntime이 함께 깔리면 GPU판과 충돌하므로 둘 다 지운 뒤 하나만 설치
pip uninstall -y onnxruntime onnxruntime-gpu

echo "[4/5] ${ORT_PKG} 설치 중..."
pip install -q "${ORT_PKG}"

echo "[5/5] 환경 점검 실행 (실제 추론 후 실행 장치 확인)..."
python src/check_env.py
