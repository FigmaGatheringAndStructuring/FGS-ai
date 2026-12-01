import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from api.deps import verify_api_key
from api.schemas.generate import ErrorResponse, GenerateRequest, GenerateResponse, Usage
from inference.analyzer import filter_elements
from inference.errors import InvalidImageError, ModelBusyError, ModelUnavailableError
from inference.image import decode_image
from inference.markdown_generator import GenerationResult, generate_markdown, stream_markdown

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(verify_api_key)])

STREAM_DESCRIPTION = """`stream: true`이면 `text/event-stream`(SSE)으로 응답한다. 응답이 바로 시작되므로
Cloudflare 100초 제한(524)에 걸리지 않는다.

```
: ping                                   ← 대기 중 연결 유지 (15초마다, 무시하면 됨)

event: start
data: {"model": "Qwen/Qwen3-VL-4B-Instruct"}

event: token
data: {"text": "# 스터디"}              ← 생성되는 글자 조각 (여러 번)

event: done
data: {"markdown": "...", "filtered_elements": [], "model": "...", "usage": {...}}   ← stream:false 응답과 같은 형식

event: error
data: {"error": "..."}                   ← 생성 중 실패 (스트림이 이미 시작돼 HTTP 상태는 200)
```

`done`의 `markdown`은 후처리(코드 블록 제거 등)를 거친 최종본이므로 화면에는 이 값을 최종으로 쓴다.
이미지 오류(400), API 키(401), 요청 형식(422)은 스트림을 시작하기 전에 일반 JSON 오류로 응답한다."""


def to_response(result: GenerationResult, removed: list[str]) -> GenerateResponse:
    return GenerateResponse(
        markdown=result.markdown,
        filtered_elements=removed,
        model=result.model_id,
        usage=Usage(
            prompt_tokens=result.prompt_tokens,
            output_tokens=result.output_tokens,
            elapsed_ms=result.elapsed_ms,
        ),
    )


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post(
    "/generate",
    response_model=GenerateResponse,
    description=STREAM_DESCRIPTION,
    responses={
        200: {"content": {"text/event-stream": {}}, "description": "stream:false면 JSON, stream:true면 SSE"},
        400: {"model": ErrorResponse, "description": "이미지 디코딩 실패"},
        401: {"model": ErrorResponse, "description": "API 키 불일치"},
        422: {"model": ErrorResponse, "description": "요청 형식 오류"},
        500: {"model": ErrorResponse, "description": "서버 내부 오류"},
        503: {"model": ErrorResponse, "description": "모델 사용 불가 또는 대기 시간 초과 (stream:false)"},
    },
)
def generate(req: GenerateRequest):
    # sync 함수라 FastAPI가 쓰레드풀에서 실행함
    try:
        image = decode_image(req.image)
    except InvalidImageError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e

    layout = req.layout
    logger.info("생성 요청하기: file=%r, page=%r, 요소 %d개, 프레임 %d개, 이미지 %dx%d, stream=%s",
                layout.file_name, layout.page_name, len(layout.elements), len(layout.frames),
                *image.size, req.stream)

    kept, removed = filter_elements(layout.file_name, layout.elements)

    if req.stream:
        def events():
            for kind, payload in stream_markdown(layout, kept, image):
                if kind == "ping":
                    yield ": ping\n\n"
                elif kind == "done":
                    yield sse("done", to_response(payload, removed).model_dump())
                else:
                    yield sse(kind, payload)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # 중간 프록시가 모아서 보내지 않게
            },
        )

    try:
        result = generate_markdown(layout, kept, image)
    except (ModelBusyError, ModelUnavailableError) as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)) from e

    return to_response(result, removed)
