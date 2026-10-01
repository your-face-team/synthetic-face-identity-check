"""Colab 실행 환경 점검 스크립트.

GPU, onnxruntime, insightface(얼굴인식), lpips(외형 지표)가
제대로 동작하는지 확인하고 결과를 한국어로 출력한다.

주의: 얼굴 이미지는 저장하거나 화면에 띄우지 않는다. (얼굴 수만 셈)

사용법: 저장소 최상위 폴더에서 `python src/check_env.py`
"""

# torch를 가장 먼저 import 해야 함.
# torch가 CUDA 관련 라이브러리를 먼저 불러와 두어야 onnxruntime이 GPU(CUDA)를 찾을 수 있음.
import torch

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

if torch.cuda.is_available():
    print(f"GPU 이름          : {torch.cuda.get_device_name(0)}")
else:
    print("GPU 이름          : (GPU를 찾을 수 없음)")
    problems.append("GPU를 사용할 수 없음 (Colab 메뉴 > 런타임 유형 변경 > T4 GPU 확인)")

print(f"torch CUDA 버전   : {torch.version.cuda}")

try:
    import onnxruntime as ort

    print(f"onnxruntime 버전  : {ort.__version__}")
    print(f"사용 가능한 실행기: {ort.get_available_providers()}")
except Exception as e:
    print(f"onnxruntime 불러오기 실패: {e}")
    problems.append("onnxruntime 불러오기 실패")

# ---------------------------------------------------------------
# 2. insightface buffalo_l 모델을 GPU(CUDA)로 불러오기
# ---------------------------------------------------------------
section("2. insightface buffalo_l (얼굴 검출·인식 모델)")

app = None
try:
    from insightface.app import FaceAnalysis

    # CUDA(GPU)를 먼저 시도하고, 안 되면 CPU로 넘어가도록 순서를 지정
    app = FaceAnalysis(
        name="buffalo_l",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    # ctx_id=0: 첫 번째 GPU 사용, det_size: 얼굴 검출 시 입력 크기
    app.prepare(ctx_id=0, det_size=(640, 640))

    # 신원 임베딩을 만드는 "인식(recognition)" 모델이 실제로 어떤 장치에서 도는지 확인
    providers = app.models["recognition"].session.get_providers()
    print(f"인식 모델 실행기  : {providers}")

    if providers and providers[0] == "CUDAExecutionProvider":
        print("→ 인식 모델이 GPU(CUDA)에서 실행됨")
    else:
        print("→ 인식 모델이 CPU에서 실행됨 (GPU 사용 실패)")
        problems.append("insightface 인식 모델이 CUDA가 아닌 CPU로 실행됨")
except Exception as e:
    print(f"buffalo_l 불러오기 실패: {e}")
    problems.append("insightface buffalo_l 불러오기 실패")

# ---------------------------------------------------------------
# 3. 내장 테스트 사진 t1에서 얼굴 검출
# ---------------------------------------------------------------
section("3. 얼굴 검출 테스트 (내장 사진 t1)")

if app is not None:
    try:
        from insightface.data import get_image

        # insightface에 들어 있는 테스트 사진을 메모리로만 읽음 (저장·표시하지 않음)
        img = get_image("t1")
        faces = app.get(img)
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
else:
    print("환경 OK")
