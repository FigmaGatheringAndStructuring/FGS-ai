"""AMD GPU(ROCm) 대응 헬퍼.

PyTorch의 ROCm 빌드는 CUDA API를 HIP으로 매핑하므로 `torch.cuda` 네임스페이스를
그대로 쓸 수 있다. 여기서는 (1) gfx1201에서 알려진 SDPA 커널 문제 회피,
(2) dtype 해석, (3) 로그용 장치 요약만 담당한다.

테스트에서 가짜 torch를 주입하므로 torch를 모듈 레벨에서 import하지 않는다.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# RDNA4(RX 9070 / 9070 XT / R9700)에서 SDPA의 flash/efficient 백엔드가
# hipErrorInvalidImage 로 죽는 사례가 있다 (ROCm/TheRock #10054).
# 해당 아키텍처에서는 math 백엔드로 내린다.
BROKEN_SDPA_ARCHS = frozenset({"gfx1201"})

# "1"이면 gfx1201에서도 SDPA flash/efficient를 그대로 쓴다.
SDPA_FLASH_ENV = "FGS_SDPA_FLASH"


def is_rocm(torch: Any) -> bool:
    """ROCm 빌드인지 확인한다. CUDA 빌드는 torch.version.hip 이 없거나 None."""
    return bool(getattr(getattr(torch, "version", None), "hip", None))


def gpu_arch(torch: Any) -> str | None:
    """`gfx1201:sramecc-:xnack-` 같은 gcnArchName에서 아키텍처만 뽑는다."""
    try:
        props = torch.cuda.get_device_properties(0)
    except Exception:  # noqa: BLE001 - CPU-only 또는 가짜 torch
        return None

    arch = getattr(props, "gcnArchName", None)
    if not arch:
        return None
    return str(arch).split(":", 1)[0]


def device_summary(torch: Any) -> str:
    """로그용 장치 설명. 예: `AMD Radeon RX 9070 (gfx1201, HIP 7.17.26434)`."""
    if not getattr(torch.cuda, "is_available", lambda: False)():
        return "cpu"

    name = torch.cuda.get_device_name(0)
    arch = gpu_arch(torch)
    if is_rocm(torch):
        return f"{name} ({arch or 'unknown arch'}, HIP {torch.version.hip})"
    return f"{name} ({arch})" if arch else name


def resolve_dtype(torch: Any, name: str) -> Any:
    """'auto' -> None (모델 설정 사용), 그 외 -> torch.<dtype>."""
    if name == "auto":
        return None
    return getattr(torch, name)


def prepare_attention(torch: Any, attn_implementation: str) -> str:
    """SDPA를 쓸 때 gfx1201의 깨진 커널을 피한다.

    `attn_implementation` 값 자체는 바꾸지 않고 PyTorch의 SDPA 백엔드만
    math로 제한한다. 반환값은 그대로 `from_pretrained(attn_implementation=...)`
    에 넘기면 된다.
    """
    if attn_implementation != "sdpa" or not is_rocm(torch):
        return attn_implementation

    arch = gpu_arch(torch)
    if arch not in BROKEN_SDPA_ARCHS:
        return attn_implementation

    if os.getenv(SDPA_FLASH_ENV, "0") == "1":
        logger.info(
            "%s: %s=1 이므로 SDPA flash/efficient 백엔드를 유지합니다.",
            arch,
            SDPA_FLASH_ENV,
        )
        return attn_implementation

    try:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    except Exception:  # noqa: BLE001 - 백엔드 API가 없는 빌드
        logger.warning("%s: SDPA 백엔드를 조정할 수 없어 그대로 진행합니다.", arch)
        return attn_implementation

    logger.warning(
        "%s: SDPA flash/efficient 커널을 끄고 math 백엔드로 실행합니다. "
        "커널이 정상인 환경이면 %s=1 로 되돌릴 수 있습니다.",
        arch,
        SDPA_FLASH_ENV,
    )
    return attn_implementation
