"""stream: true (SSE) 동작 확인. 실제 모델 대신 가짜 생성기를 쓴다."""

import json
import queue
import sys
import threading
import types

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app
from inference import markdown_generator, model_loader
from inference.errors import ModelUnavailableError
from inference.markdown_generator import GenerationConfig, _run_model_stream
from inference.model_loader import LoadedModel, ModelConfig
from tests.conftest import make_png_b64
from tests.test_api import layout

FAKE_LOADED = LoadedModel(model=None, processor=None, config=ModelConfig(model_id="fake/qwen"))


def body(**overrides):
    data = {"layout": layout(), "image": make_png_b64(), "stream": True}
    data.update(overrides)
    return data


def parse_sse(text: str) -> list[tuple[str, object]]:
    events = []
    for block in text.strip().split("\n\n"):
        if block.startswith(":"):
            events.append(("ping", None))
            continue
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(model_loader, "load_model", lambda config=None: FAKE_LOADED)
    monkeypatch.delenv("AI_API_KEY", raising=False)
    monkeypatch.delenv("PRELOAD_MODEL", raising=False)
    with TestClient(app) as c:
        yield c


def fake_stream(chunks, final=None):
    def run(loaded, image, prompt, config, cancel):
        for c in chunks:
            yield "token", c
        yield "final", final or ("".join(chunks), 100, len(chunks))
    return run


def test_streams_tokens_then_done(client, monkeypatch):
    monkeypatch.setattr(markdown_generator, "_run_model_stream",
                        fake_stream(["```markdown\n# 스터디", " 앱\n", "## 개요\n```"]))
    res = client.post("/generate", json=body())
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")

    events = parse_sse(res.text)
    kinds = [k for k, _ in events]
    assert kinds == ["start", "token", "token", "token", "done"]
    assert events[0][1] == {"model": "fake/qwen"}
    assert events[1][1] == {"text": "```markdown\n# 스터디"}

    done = events[-1][1]
    assert done["markdown"] == "# 스터디 앱\n## 개요\n"  # 코드 블록이 벗겨진 최종본
    assert done["model"] == "fake/qwen"
    assert done["usage"]["prompt_tokens"] == 100
    assert done["usage"]["output_tokens"] == 3
    assert done["filtered_elements"] == []


def test_stream_false_still_returns_json(client, monkeypatch):
    monkeypatch.setattr(markdown_generator, "_run_model", lambda *a: ("# 문서", 10, 5))
    res = client.post("/generate", json=body(stream=False))
    assert res.status_code == 200
    assert res.json()["markdown"] == "# 문서\n"


def test_bad_image_fails_before_streaming(client):
    res = client.post("/generate", json=body(image="aGVsbG8="))
    assert res.status_code == 400
    assert set(res.json()) == {"error"}


def test_model_load_failure_is_error_event(client, monkeypatch):
    def broken(config=None):
        raise RuntimeError("CUDA not available")

    monkeypatch.setattr(model_loader, "load_model", broken)
    events = parse_sse(client.post("/generate", json=body()).text)
    assert events == [("error", {"error": "모델을 불러오지 못했습니다: CUDA not available"})]


def test_generation_error_after_start(client, monkeypatch):
    def run(loaded, image, prompt, config, cancel):
        yield "token", "# 앞부분"
        raise ModelUnavailableError("GPU 메모리가 부족합니다")

    monkeypatch.setattr(markdown_generator, "_run_model_stream", run)
    events = parse_sse(client.post("/generate", json=body()).text)
    assert [k for k, _ in events] == ["start", "token", "error"]
    assert events[-1][1] == {"error": "GPU 메모리가 부족합니다"}


def test_sends_ping_while_waiting(monkeypatch):
    """GPU 차례를 기다리거나 첫 글자가 늦게 나와도 연결 유지용 ping을 보낸다."""
    release = threading.Event()

    def slow(loaded, image, prompt, config, cancel):
        release.wait(5)
        yield "final", ("# 끝", 1, 1)

    monkeypatch.setattr(model_loader, "load_model", lambda config=None: FAKE_LOADED)
    monkeypatch.setattr(markdown_generator, "_run_model_stream", slow)

    from api.schemas.generate import FigmaPageLayout
    gen = markdown_generator.stream_markdown(
        FigmaPageLayout(**layout()), [], Image.new("RGB", (8, 8)), heartbeat=0.05,
    )
    assert next(gen) == ("start", {"model": "fake/qwen"})
    assert next(gen) == ("ping", None)
    release.set()
    kinds = [k for k, _ in gen]
    assert kinds[-1] == "done"


def test_closing_stream_cancels_generation(monkeypatch):
    seen_cancel = threading.Event()
    started = threading.Event()

    def run(loaded, image, prompt, config, cancel):
        started.set()
        yield "token", "a"
        cancel.wait(5)  # 클라이언트가 끊으면 cancel이 켜져야 함
        if cancel.is_set():
            seen_cancel.set()
        yield "final", ("a", 1, 1)

    monkeypatch.setattr(model_loader, "load_model", lambda config=None: FAKE_LOADED)
    monkeypatch.setattr(markdown_generator, "_run_model_stream", run)

    from api.schemas.generate import FigmaPageLayout
    gen = markdown_generator.stream_markdown(FigmaPageLayout(**layout()), [], Image.new("RGB", (8, 8)))
    assert next(gen)[0] == "start"
    assert next(gen) == ("token", {"text": "a"})
    gen.close()  # 연결 끊김
    assert seen_cancel.wait(5)


# ---------- _run_model_stream: 가짜 torch / transformers ----------

class FakeStreamer:
    def __init__(self, tokenizer, **kwargs):
        self.q: queue.Queue = queue.Queue()

    def feed(self, text):
        self.q.put(text)

    def end(self):
        self.q.put(None)

    def __iter__(self):
        while (item := self.q.get()) is not None:
            yield item


class FakeTensor:
    def __init__(self, n):
        self.shape = (1, n)

    def to(self, device):
        return self


class FakeInputs(dict):
    def to(self, device):
        return self


class FakeProcessor:
    tokenizer = object()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "PROMPT"

    def __call__(self, text, images, return_tensors):
        return FakeInputs(input_ids=FakeTensor(4))


class FakeModel:
    device = "cuda:0"

    def __init__(self, fail=None):
        self.fail = fail
        self.kwargs = None

    def generate(self, **kwargs):
        self.kwargs = kwargs
        streamer = kwargs["streamer"]
        if self.fail:
            raise self.fail
        for t in ["# 제", "목", "\n"]:
            streamer.feed(t)
        streamer.end()
        return FakeTensor(4 + 3)


@pytest.fixture
def fake_libs(monkeypatch):
    import contextlib

    class OOM(RuntimeError):
        pass

    torch = types.ModuleType("torch")
    torch.inference_mode = contextlib.nullcontext
    torch.cuda = types.SimpleNamespace(OutOfMemoryError=OOM, empty_cache=lambda: None, is_available=lambda: False)
    transformers = types.ModuleType("transformers")
    transformers.TextIteratorStreamer = FakeStreamer
    transformers.StoppingCriteria = object
    transformers.StoppingCriteriaList = list
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    return torch


def loaded_with(model):
    return LoadedModel(model=model, processor=FakeProcessor(), config=ModelConfig())


def test_run_model_stream_yields_tokens_and_counts(fake_libs):
    model = FakeModel()
    out = list(_run_model_stream(loaded_with(model), Image.new("RGB", (8, 8)), "u",
                                 GenerationConfig(temperature=0), threading.Event()))
    assert out == [("token", "# 제"), ("token", "목"), ("token", "\n"), ("final", ("# 제목\n", 4, 3))]
    assert model.kwargs["do_sample"] is False
    assert len(model.kwargs["stopping_criteria"]) == 1


def test_run_model_stream_stopping_criteria_follows_cancel(fake_libs):
    model = FakeModel()
    cancel = threading.Event()
    list(_run_model_stream(loaded_with(model), Image.new("RGB", (8, 8)), "u", GenerationConfig(), cancel))
    stop = model.kwargs["stopping_criteria"][0]
    assert stop(None, None) is False
    cancel.set()
    assert stop(None, None) is True


def test_run_model_stream_oom(fake_libs):
    model = FakeModel(fail=fake_libs.cuda.OutOfMemoryError())
    with pytest.raises(ModelUnavailableError):
        list(_run_model_stream(loaded_with(model), Image.new("RGB", (8, 8)), "u",
                               GenerationConfig(), threading.Event()))
