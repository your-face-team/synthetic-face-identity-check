#!/bin/bash
# Colab 환경 설치 스크립트
# 사용법: 저장소 폴더에서 `bash setup_colab.sh`
set -e  # 중간에 명령이 실패하면 바로 멈춤

# 이 스크립트가 있는 폴더(저장소 최상위)로 이동
cd "$(dirname "$0")"

echo "[1/4] 필요한 패키지 설치 중..."
# 설치 후 protobuf 버전 충돌 경고가 나올 수 있으나, 이 프로젝트에서 쓰지 않는 패키지라 무시해도 됨
pip install -q -r requirements.txt

echo "[2/4] onnxruntime 정리 중..."
# insightface 설치 과정에서 CPU용 onnxruntime이 함께 깔리면 GPU를 못 쓰므로 둘 다 지움
pip uninstall -y onnxruntime onnxruntime-gpu

echo "[3/4] Colab CUDA 12용 onnxruntime-gpu 1.22.0 재설치 중..."
# 1.30 등 최신 버전은 CUDA 13용이라 Colab(CUDA 12.8)에서 GPU를 못 씀
pip install -q onnxruntime-gpu==1.22.0

echo "[4/4] 환경 점검 실행..."
python src/check_env.py
