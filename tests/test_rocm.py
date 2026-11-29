"""ROCm 헬퍼는 실제 torch 없이 가짜 객체로 검증한다."""

import types

from inference import rocm


class FakeCuda:
    def __init__(self, available=True, arch="gfx1201:sramecc-:xnack-"):
        self.available = available
        self.arch = arch

    def is_available(self):
        return self.available

    def get_device_name(self, index=0):
        return "AMD Radeon RX 9070"

    def get_device_properties(self, index=0):
        if not self.available:
            raise RuntimeError("no ROCm GPU")
        return types.SimpleNamespace(gcnArchName=self.arch)


class FakeSdpBackends:
    def __init__(self):
        self.flash = None
        self.mem_efficient = None

    def enable_flash_sdp(self, value):
        self.flash = value

    def enable_mem_efficient_sdp(self, value):
        self.mem_efficient = value


def make_torch(hip="7.17.26434", arch="gfx1201:sramecc-:xnack-", available=True):
    torch = types.SimpleNamespace()
    torch.version = types.SimpleNamespace(hip=hip)
    torch.cuda = FakeCuda(available=available, arch=arch)
    torch.backends = types.SimpleNamespace(cuda=FakeSdpBackends())
    torch.bfloat16 = "torch.bfloat16"
    torch.float16 = "torch.float16"
    torch.float32 = "torch.float32"
    return torch


def test_is_rocm():
    assert rocm.is_rocm(make_torch())
    assert not rocm.is_rocm(make_torch(hip=None))


def test_gpu_arch_strips_suffix():
    assert rocm.gpu_arch(make_torch()) == "gfx1201"
    assert rocm.gpu_arch(make_torch(available=False)) is None


def test_device_summary_rocm():
    assert rocm.device_summary(make_torch()) == (
        "AMD Radeon RX 9070 (gfx1201, HIP 7.17.26434)"
    )


def test_device_summary_cpu():
    assert rocm.device_summary(make_torch(available=False)) == "cpu"


def test_resolve_dtype():
    torch = make_torch()
    assert rocm.resolve_dtype(torch, "auto") is None
    assert rocm.resolve_dtype(torch, "bfloat16") == "torch.bfloat16"


def test_prepare_attention_disables_flash_on_gfx1201(monkeypatch):
    monkeypatch.delenv(rocm.SDPA_FLASH_ENV, raising=False)
    torch = make_torch()

    assert rocm.prepare_attention(torch, "sdpa") == "sdpa"
    assert torch.backends.cuda.flash is False
    assert torch.backends.cuda.mem_efficient is False


def test_prepare_attention_env_override(monkeypatch):
    monkeypatch.setenv(rocm.SDPA_FLASH_ENV, "1")
    torch = make_torch()

    assert rocm.prepare_attention(torch, "sdpa") == "sdpa"
    assert torch.backends.cuda.flash is None
    assert torch.backends.cuda.mem_efficient is None


def test_prepare_attention_leaves_other_modes(monkeypatch):
    monkeypatch.delenv(rocm.SDPA_FLASH_ENV, raising=False)
    torch = make_torch()

    assert rocm.prepare_attention(torch, "eager") == "eager"
    assert torch.backends.cuda.flash is None


def test_prepare_attention_leaves_other_archs(monkeypatch):
    monkeypatch.delenv(rocm.SDPA_FLASH_ENV, raising=False)
    torch = make_torch(arch="gfx90a:sramecc+:xnack-")

    assert rocm.prepare_attention(torch, "sdpa") == "sdpa"
    assert torch.backends.cuda.flash is None


def test_prepare_attention_cuda_build(monkeypatch):
    monkeypatch.delenv(rocm.SDPA_FLASH_ENV, raising=False)
    torch = make_torch(hip=None)

    assert rocm.prepare_attention(torch, "sdpa") == "sdpa"
    assert torch.backends.cuda.flash is None
