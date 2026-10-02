"""Colab 실행 환경 점검 스크립트.

GPU, onnxruntime, insightface(얼굴인식), lpips(외형 지표)가
제대로 동작하는지 확인하고 결과를 한국어로 출력한다.

핵심: 얼굴인식 모델 5개가 실제 추론 '후'에도 GPU(CUDA)에서 도는지 확인한다.
      (준비 직후 설정만 보면 CUDA로 보여도, 첫 추론에서 cuDNN 오류가 나면 CPU로 몰래 넘어갈 수 있음)

주의: 얼굴 이미지는 저장하거나 화면에 띄우지 않는다. (얼굴 수만 셈)

사용법: 저장소 최상위 폴더에서 `python src/check_env.py`
        문제가 있으면 종료 코드 1로 끝난다 (setup_colab.sh가 '설치 완료'로 표시하지 않도록).
"""

# torch를 가장 먼저 import 해야 함.
# torch가 CUDA 관련 라이브러리를 먼저 불러와 두어야 onnxruntime이 GPU(CUDA)를 찾을 수 있음.
import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 저장소 최상위 (src 모듈을 불러오기 위해)

from src import face  # noqa: E402

# 발견된 문제를 모아 두는 목록. 마지막에 비어 있으면 "환경 OK".
problems = []


def section(title):
    """보기 좋게 구분선과 제목을 출력하는 도우미 함수."""
    print()
    print("=" * 50)
    print(title)
    print("=" * 50)


# ---------------------------------------------------------------
# 1. GPU와 버전 정보
# ---------------------------------------------------------------
section("1. GPU / 버전 정보")

env = face.env_info()
CPU_MODE = not torch.cuda.is_available()
if CPU_MODE:
    # GPU가 없으면 CPU 모드로 진행 (실패로 처리하지 않음). GPU가 있는데 CPU로 몰래 넘어가는 경우만 문제로 봄
    print("GPU 없음 → CPU 모드로 진행 (처리 시간이 GPU보다 훨씬 김)")
print(f"GPU 이름          : {env['gpu'] or '(GPU 없음)'}")
print(f"torch CUDA 버전   : {env['torch_cuda']}")
print(f"cuDNN 버전        : {env['cudnn']}")
print(f"onnxruntime 버전  : {env['onnxruntime']}")
print(f"CUDA 실행 옵션    : {env['cuda_provider_options']}")
try:
    import onnxruntime as ort
    print(f"사용 가능한 실행기: {ort.get_available_providers()}")
except Exception as e:
    print(f"onnxruntime 불러오기 실패: {e}")
    problems.append("onnxruntime 불러오기 실패")

# ---------------------------------------------------------------
# 2. insightface buffalo_l 5개 모델: 시험 추론 '후' 실행기 확인
# ---------------------------------------------------------------
section("2. insightface buffalo_l (모델 5개, 시험 추론 후 실행기)")

app = None
try:
    # require_gpu=False: 여기서는 멈추지 않고 결과를 모두 출력한 뒤 판정
    app = face.load_app(allowed_modules=None, require_gpu=False, allow_cpu=CPU_MODE)
    for name, prov in face.model_providers(app).items():
        if CPU_MODE:
            mark = "CPU 모드"
        else:
            mark = "GPU" if prov == "CUDAExecutionProvider" else "← CPU로 넘어감"
            if prov != "CUDAExecutionProvider":
                problems.append(f"insightface '{name}' 모델이 추론 후 {prov}에서 실행됨 (GPU가 있는데 CPU로 넘어감)")
        print(f"  {name:<16}: {prov}  {mark}")
except Exception as e:
    print(f"buffalo_l 불러오기·추론 실패: {e}")
    problems.append("insightface buffalo_l 불러오기·추론 실패")

# ---------------------------------------------------------------
# 3. 내장 테스트 사진 t1에서 얼굴 검출
# ---------------------------------------------------------------
section("3. 얼굴 검출 테스트 (내장 사진 t1)")

if app is not None:
    try:
        from insightface.data import get_image

        # insightface에 들어 있는 테스트 사진을 메모리로만 읽음 (저장·표시하지 않음)
        faces = app.get(get_image("t1"))
        print(f"검출된 얼굴 수    : {len(faces)}")
        if len(faces) == 0:
            problems.append("테스트 사진에서 얼굴이 하나도 검출되지 않음")
    except Exception as e:
        print(f"얼굴 검출 실패: {e}")
        problems.append("얼굴 검출 테스트 실패")
else:
    print("건너뜀 (모델을 불러오지 못함)")

# ---------------------------------------------------------------
# 4. lpips (외형 유사도 지표) 모델 불러오기
# ---------------------------------------------------------------
section("4. lpips (net='alex')")

try:
    import lpips

    loss_fn = lpips.LPIPS(net="alex", verbose=False)
    print("lpips 불러오기 성공")
except Exception as e:
    print(f"lpips 불러오기 실패: {e}")
    problems.append("lpips 불러오기 실패")

# ---------------------------------------------------------------
# 최종 결과 (마지막 줄)
# ---------------------------------------------------------------
print()
if problems:
    print("문제 있음: " + "; ".join(problems))
    sys.exit(1)
print("환경 OK" + (" (CPU 모드)" if CPU_MODE else ""))
