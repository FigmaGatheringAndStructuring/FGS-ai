#!/usr/bin/env bash
#
# Radeon RX 9070 (gfx1201) + WSL2/Ubuntu용 ROCm 학습 환경 준비.
# Windows AMD 드라이버와 WSL용 ROCDXG가 이미 설치돼 있어야 한다.
#
# 사용:
#   bash scripts/rocm_setup.sh
#   ROCM_VENV="$HOME/rocm-test/venv" bash scripts/rocm_setup.sh   # 경로 지정
#   SKIP_INSTALL=1 bash scripts/rocm_setup.sh                      # 설치 생략, 검증만
#
# 참고: https://rocm.docs.amd.com/projects/rocm-cli/en/latest/install/wsl.html
#
# 환경 변수:
#   ROCM_VENV        가상환경 경로 (기본: ~/rocm-test/venv)
#   ROCM_TMP         pip 임시 디렉터리 (기본: ~/rocm-test/tmp)
#   AMD_INDEX        AMD 휠 인덱스 (기본: https://stable.repo.amd.com/rocm/whl-next/)
#   TORCH_SPEC       torch 설치 스펙 (기본: torch[device-gfx1201]==2.15.0+rocm10.2.0)
#   TORCHVISION_SPEC torchvision 설치 스펙 (실패해도 계속)
#   NUMPY_SPEC       numpy 설치 스펙 (기본: numpy==2.5.5)
#   WITH_TORCHVISION 0이면 torchvision 설치 생략

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ROCM_VENV="${ROCM_VENV:-$HOME/rocm-test/venv}"
ROCM_TMP="${ROCM_TMP:-$HOME/rocm-test/tmp}"
AMD_INDEX="${AMD_INDEX:-https://stable.repo.amd.com/rocm/whl-next/}"
TORCH_SPEC="${TORCH_SPEC:-torch[device-gfx1201]==2.15.0+rocm10.2.0}"
TORCHVISION_SPEC="${TORCHVISION_SPEC:-torchvision==0.30.0+rocm10.2.0}"
NUMPY_SPEC="${NUMPY_SPEC:-numpy==2.5.5}"

export PIP_DISABLE_PIP_VERSION_CHECK=1

# WSL의 /tmp는 보통 7.9GiB tmpfs라 PyTorch 휠을 풀 공간이 부족하다.
mkdir -p "$ROCM_TMP"
export TMPDIR="$ROCM_TMP"

if [ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]; then
  echo "[WARN] HSA_OVERRIDE_GFX_VERSION=$HSA_OVERRIDE_GFX_VERSION 이 설정돼 있습니다."
  echo "       gfx1201은 ROCm 7.x부터 네이티브 지원이라 unset 하는 편이 안전합니다."
fi

if [ ! -x "$ROCM_VENV/bin/python" ]; then
  echo "[1/4] 가상환경 생성: $ROCM_VENV"
  python3 -m venv "$ROCM_VENV"
fi

# shellcheck disable=SC1091
source "$ROCM_VENV/bin/activate"

if [ "${SKIP_INSTALL:-0}" != "1" ]; then
  echo "[2/4] torch 설치: $TORCH_SPEC"
  python -m pip install -U pip
  python -m pip install --no-cache-dir --index-url "$AMD_INDEX" "$TORCH_SPEC"
  python -m pip install --no-cache-dir --index-url https://pypi.org/simple "$NUMPY_SPEC"

  if [ "${WITH_TORCHVISION:-1}" = "1" ]; then
    echo "[2/4] torchvision 설치: $TORCHVISION_SPEC"
    python -m pip install --no-cache-dir --index-url "$AMD_INDEX" "$TORCHVISION_SPEC" || \
      echo "[WARN] torchvision 휠 설치 실패. Qwen3-VL 프로세서가 torchvision을 요구하면" \
           "TORCHVISION_SPEC을 환경에 맞게 지정해 다시 실행하세요."
  fi

  echo "[2/4] 나머지 패키지 설치"
  python -m pip install --no-cache-dir -r requirements.txt
fi

echo "[3/4] ROCDXG 심볼 오류 복구"
# /opt/rocm/lib/librocdxg.so 가 undefined symbol: hsaKmtSetPersistingCacheSize 로
# 실패하면 venv에 들어 있는 librocdxg.so.1을 가리키게 한다.
dxg="$(find "$ROCM_VENV" -name librocdxg.so.1 -print -quit)"
if [ -n "$dxg" ]; then
  link="${dxg%/*}/librocdxg.so"
  if [ ! -e "$link" ]; then
    ln -sfnT librocdxg.so.1 "$link"
  fi
  ls -l "$link"
else
  echo "[WARN] venv에서 librocdxg.so.1을 찾지 못했습니다. WSL이 아니면 정상입니다."
fi

echo "[4/4] GPU 검증"
python - <<'PY'
import torch

assert torch.version.hip, "ROCm 빌드가 아닙니다. CUDA 빌드가 설치됐는지 확인하세요."
assert torch.cuda.is_available(), "ROCm GPU를 찾을 수 없습니다."

print(torch.cuda.get_device_name(0), "HIP", torch.version.hip, flush=True)

# 역전파
x = torch.randn(256, 256, device="cuda", requires_grad=True)
(x @ x.T).mean().backward()
torch.cuda.synchronize()
print("GPU 역전파 성공")

# gfx1201은 SDPA flash/efficient 커널이 깨지는 사례가 있다.
# 실패해도 코드가 자동으로 math 백엔드로 내리므로 학습은 가능하다.
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q = torch.randn(2, 8, 2048, 128, device="cuda", dtype=torch.bfloat16)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        torch.nn.functional.scaled_dot_product_attention(q, q, q)
    torch.cuda.synchronize()
    print("SDPA flash 커널: OK (FGS_SDPA_FLASH=1 로 켤 수 있음)")
except Exception as exc:  # noqa: BLE001
    print(f"SDPA flash 커널 실패({type(exc).__name__}) -> math 백엔드 자동 사용")
PY

echo
echo "완료. 다음 명령으로 활성화:"
echo "  source \"$ROCM_VENV/bin/activate\""
echo
echo "권장 환경 변수:"
echo "  export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True"
echo
echo "16GB VRAM 학습 예:"
echo "  MAX_LENGTH=4096 MAX_PIXELS=401408 GRAD_ACCUM=16 bash training/scripts/run_comparison.sh"
