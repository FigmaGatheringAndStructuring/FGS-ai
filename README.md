# figma-ai

MoEMoE뀽의 AI 서버. Axum 백엔드만 호출하는 내부 서버다.

## 구조

- `api/` FastAPI 서버
  - `main.py` 앱, `/health`, 공통 오류 처리
  - `routes/generate.py` `POST /generate`
  - `schemas/generate.py` 요청·응답 형식
  - `deps.py` API 키 검사
- `inference/`
  - `model_loader.py` Qwen3-VL 로딩 (프로세스당 1번)
  - `markdown_generator.py` 프롬프트 구성, 생성, 후처리
  - `image.py` base64 이미지 디코딩
  - `analyzer.py` JEV 기반 요소 필터링 (TODO, 지금은 전부 통과)
  - `errors.py` 추론 오류 종류
- `training/` 데이터셋, 학습 스크립트, 설정
- `tests/`

## API

### `POST /generate`

요청은 FGS-backend 타입을 그대로 쓴다.

- `layout`: `GET /api/figma/page` 응답(`FigmaPageLayout`) 그대로
- `image`: `GET /api/figma/page/render` 로 받은 PNG를 base64로 인코딩한 값

```json
{
  "layout": {
    "file_key": "abc123",
    "file_name": "스터디 앱 기획",
    "page_id": "0:1",
    "page_name": "Page 1",
    "elements": [
      { "id": "1:2", "name": "기능 정리", "element_type": "SECTION",
        "bounding_box": { "x": 120, "y": 40, "width": 800, "height": 600 } }
    ],
    "frames": [
      { "id": "1:3", "name": "로그인 화면", "element_type": "FRAME",
        "bounding_box": { "x": 140, "y": 60, "width": 300, "height": 200 } }
    ],
    "bounding_box": { "x": 120, "y": 40, "width": 800, "height": 600 }
  },
  "image": "<base64 PNG, data:image/png;base64, 접두어 허용>"
}
```

요소 좌표는 이미지 크기와 `layout.bounding_box`로 렌더 scale을 계산해 이미지 픽셀 좌표로 바꾼 뒤 프롬프트에 넣는다.
보드의 글자 내용은 모델이 이미지에서 직접 읽는다.

응답 `200`
```json
{
  "markdown": "# 스터디 앱 기획\n\n## 개요\n...",
  "filtered_elements": [],
  "model": "Qwen/Qwen3-VL-8B-Instruct",
  "usage": { "prompt_tokens": 1830, "output_tokens": 642, "elapsed_ms": 21400 }
}
```

오류 응답은 FGS-backend의 `ErrorResponse`와 같은 형식이다.

```json
{ "error": "이미지를 열 수 없습니다: ..." }
```

| 코드 | 의미 | Axum에서 할 일 |
|---|---|---|
| 400 | 이미지 디코딩 실패 | 작업 실패 처리 (재시도 X) |
| 401 | `AI_API_KEY` 불일치 | 설정 확인 |
| 422 | 요청 형식 오류 | 작업 실패 처리 |
| 503 | 모델 사용 불가 / GPU 대기 시간 초과 | 잠시 후 재시도 |
| 500 | 서버 내부 오류 | 작업 실패 처리, 로그 확인 |

생성은 GPU 하나에서 한 번에 하나씩 처리한다. 요청 하나에 수십 초가 걸릴 수 있으므로
Axum의 HTTP 클라이언트 타임아웃은 넉넉하게(예: 10분) 잡는다.

### 스트리밍 (`"stream": true`)

요청 본문에 `"stream": true`를 넣으면 `text/event-stream`(SSE)으로 응답한다. 응답이 바로 시작되고
15초마다 `: ping`을 보내므로 Cloudflare 터널의 100초 제한(524)에 걸리지 않는다.

```
event: start   data: {"model": "..."}
event: token   data: {"text": "..."}          (여러 번)
event: done    data: {stream:false 응답과 같은 JSON}
event: error   data: {"error": "..."}
```

`done`의 `markdown`이 후처리된 최종본이다. 연결이 끊기면 서버는 생성을 멈춘다.
자세한 형식은 `/docs`의 `/generate` 설명 참고. 서버에서 확인: `python scripts/smoke_test.py --stream`

### `GET /health`

```json
{ "status": "ok", "model_loaded": true, "model": "Qwen/Qwen3-VL-8B-Instruct" }
```

## 설치 (DGX Spark, Linux aarch64)

```bash
# 0. 확인: GPU와 CUDA 버전
nvidia-smi
python3 --version            # 3.10 이상

# 1. 가상환경
cd figma-ai
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip

# 2. PyTorch (CUDA 빌드) 먼저 설치
#    nvidia-smi에 나온 CUDA 버전에 맞는 명령을 https://pytorch.org/get-started/locally/ 에서 확인
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 3. 나머지 패키지
pip install -r requirements.txt

# 4. 환경 변수
cp .env.example .env         # 필요하면 값 수정

# 5. 모델 미리 받기 (선택, 8B 기준 약 17GB)
set -a; source .env; set +a
hf download Qwen/Qwen3-VL-8B-Instruct

# 6. 실행
uvicorn api.main:app --host 127.0.0.1 --port 8001 --env-file .env
curl http://127.0.0.1:8001/health    # {"status":"ok","model_loaded":true}
```

pip로 설치한 torch가 GPU를 못 잡으면(`cuda.is_available()`이 False) NVIDIA NGC PyTorch 컨테이너를 쓴다.

```bash
docker run --gpus all -it --rm -p 127.0.0.1:8001:8001 \
  -v $PWD:/app -v /data/hf-cache:/data/hf-cache -w /app \
  nvcr.io/nvidia/pytorch:<태그> bash
# 컨테이너 안에는 torch가 이미 있으므로 3단계부터 진행
pip install -r requirements.txt
```

## 설치 (ROCm, Radeon RX 9070 / gfx1201, WSL2) — 선택

> 기본 실행 환경은 위의 DGX Spark(CUDA)다. 이 절은 팀원 로컬 AMD GPU에서 학습할 때만 쓴다.
> 코드는 두 환경에서 같이 동작한다 (`inference/rocm.py`의 처리는 ROCm에서만 적용되고 CUDA에서는 아무것도 하지 않는다).

Ubuntu 26.04 WSL 2 + Radeon RX 9070(`gfx1201`) + PyTorch 2.15.0 + ROCm 10.2.0에서
GPU 역전파까지 확인한 조합이다. Windows AMD 드라이버와 WSL용 ROCDXG가 먼저 설치돼 있어야 한다.

```bash
sudo apt install -y python3-venv python3-pip
bash scripts/rocm_setup.sh
source ~/rocm-test/venv/bin/activate
```

`scripts/rocm_setup.sh`가 하는 일:

1. `~/rocm-test/tmp`를 pip 임시 디렉터리로 쓴다. WSL의 `/tmp`는 약 7.9GiB tmpfs라 PyTorch 휠을 풀 공간이 부족하다.
2. AMD 인덱스에서 `torch[device-gfx1201]==2.15.0+rocm10.2.0`, `numpy==2.5.5`, torchvision을 설치한다.
3. `/opt/rocm/lib/librocdxg.so`의 `undefined symbol: hsaKmtSetPersistingCacheSize` 오류를 피하려고 venv의 `librocdxg.so.1`을 가리키는 링크를 만든다.
4. GPU 역전파와 SDPA 커널을 확인한다.

수동으로 하려면:

```bash
mkdir -p "$HOME/rocm-test/tmp"
export TMPDIR="$HOME/rocm-test/tmp"

python3 -m venv "$HOME/rocm-test/venv"
source "$HOME/rocm-test/venv/bin/activate"

python -m pip install --no-cache-dir \
  --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  'torch[device-gfx1201]==2.15.0+rocm10.2.0'
python -m pip install --no-cache-dir --index-url https://pypi.org/simple 'numpy==2.5.5'
python -m pip install -r requirements.txt

# librocdxg 심볼 오류가 나면
dxg=$(find "$HOME/rocm-test/venv" -name librocdxg.so.1 -print -quit)
[ -n "$dxg" ] && ln -sfnT librocdxg.so.1 "${dxg%/*}/librocdxg.so"

python - <<'PY'
import torch
assert torch.version.hip and torch.cuda.is_available(), "ROCm GPU를 찾을 수 없음"
print(torch.cuda.get_device_name(0), "HIP", torch.version.hip)
x = torch.randn(256, 256, device="cuda", requires_grad=True)
(x @ x.T).mean().backward()
torch.cuda.synchronize()
print("GPU 역전파 성공")
PY
```

정상 출력 예:

```text
AMD Radeon RX 9070 HIP 7.17.26434
GPU 역전파 성공
```

### gfx1201 주의

- `HSA_OVERRIDE_GFX_VERSION`은 설정하지 않는다. gfx1201은 ROCm 7.x부터 네이티브 지원이다.
- SDPA의 flash/efficient 커널이 `hipErrorInvalidImage`로 죽는 사례가 있다.
  `train.py`/`evaluate.py`/`model_loader.py`는 gfx1201에서 이 커널을 자동으로 끄고 math 백엔드로 내린다.
  커널이 정상인 환경이면 `FGS_SDPA_FLASH=1`로 되돌린다 (`scripts/rocm_setup.sh`가 OK/실패를 알려 준다).
  이 변수는 서버에서는 `.env`로, 학습 스크립트에서는 셸 환경 변수로 준다.
- math 백엔드는 attention 행렬을 메모리에 만든다. 16GB VRAM에서는 `--max-length`를 4096 이하로 잡는다.
- `NumCUPerArray` 토폴로지 경고는 무시해도 된다.
- 8B 모델은 16GB에서 학습할 수 없다. 4B + LoRA로 진행한다.

권장 환경 변수:

```bash
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True   # 단편화 완화
export MIOPEN_USER_DB_PATH="/tmp/miopen-$USER"
export MIOPEN_CUSTOM_CACHE_DIR="/tmp/miopen-cache-$USER"
```

16GB VRAM 학습 예:

```bash
MAX_LENGTH=4096 MAX_PIXELS=401408 GRAD_ACCUM=16 \
  bash training/scripts/run_comparison.sh
```

## 로컬 개발 (Windows, 모델 없이)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install fastapi "uvicorn[standard]" pydantic pillow pytest httpx
pytest
uvicorn api.main:app --port 8001 --env-file .env   # PRELOAD_MODEL=0 으로 두기
```

모델 가중치는 저장소에 넣지 않는다.

## 학습 데이터셋과 모델 비교

`training/datasets/fetch_figma.py` 가 만든 `index.json` 의 `output`(=output1) / `output2` 컬럼을 정답으로 쓴다.

```bash
# output2 만 사용
python training/scripts/prepare_dataset.py --answer-keys output2

# output1 + output2 를 모두 사용 (항목당 2개 샘플)
python training/scripts/prepare_dataset.py --answer-keys output output2
```

기본 검증 비율은 20%다. 현재 200개 항목 기준으로 train 160개 / validation 40개다.
검증 개수를 직접 고정하려면 `--val-size`를 준다. 이미 `split.json`이 있으면
기존 검증 항목을 유지하므로, 새 비율/개수로 다시 나누려면 `--force-split`을 함께 준다.

```bash
# 현재 데이터 기준 validation 40개 고정
python training/scripts/prepare_dataset.py --answer-keys output2 --val-size 40 --force-split

# 비율로 지정
python training/scripts/prepare_dataset.py --answer-keys output2 --val-ratio 0.2 --force-split
```

현재 생성 결과:

| 데이터셋 | train | validation |
|---|---:|---:|
| `output2` | 160 | 40 |
| `output1_output2` | 320 (항목당 2개) | 80 (40개 항목 × 2) |

`run_comparison.sh`는 기본적으로 `VAL_SIZE=40`을 사용한다.

파일 위치:

- `training/datasets/output2/{train,validation}.jsonl`
- `training/datasets/output1_output2/{train,validation}.jsonl`
- `training/datasets/split.json` — 두 데이터셋이 같은 검증 항목을 쓰도록 고정하는 분할 정보

두 모델을 학습하고 베이스 모델까지 같은 검증셋으로 비교하려면:

```bash
bash training/scripts/run_comparison.sh

# Figma 데이터부터 새로 받으려면 (training/datasets 에 figma_links*.csv 필요)
FETCH=1 bash training/scripts/run_comparison.sh
```

이 스크립트는 데이터셋 2개 생성 → LoRA 학습 2회 → `training/scripts/evaluate.py` 실행 순서로 동작한다.
세 모델(파인튜닝 안 한 베이스 / output2만 학습 / output1+output2 학습)은 모두
`training/datasets/output2/validation.jsonl` 로 평가한다.

결과는 `training/eval_results/` 에 저장된다.

- `report.md` — 모델별 ROUGE-L F1(베이스 대비 Δ), token F1, BERTScore(P/R/F1),
  Semantic Similarity, exact match, 길이 비율 비교 표
- `results.json` — 요약 지표
- `predictions_<모델>.jsonl` — 샘플별 정답/예측 전문

BERTScore와 Semantic Similarity는 추가 패키지가 필요하다. 학습/추론 환경과 분리해서
평가할 때만 설치한다.

```bash
pip install -r training/requirements-eval.txt
```

기본 모델은 각각 `bert-base-multilingual-cased`,
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` 이고,
`--bertscore-model`, `--semantic-model` 로 바꿀 수 있다. 지표 모델은 기본적으로
CPU에서 돌며(`--metric-device`), 한 번만 로딩해 모든 모델 비교에 재사용한다.
어휘 지표만 필요하면 `--no-bertscore --no-semantic` 을 붙인다.

학습 설정은 환경 변수로 바꿀 수 있다 (`MODEL`, `EPOCHS`, `LR`, `LORA_R`, `VAL_RATIO`, `EVAL_ARGS` 등).

