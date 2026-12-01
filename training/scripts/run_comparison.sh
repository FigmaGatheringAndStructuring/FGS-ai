#!/usr/bin/env bash
#
# 1) output2 만 사용한 데이터셋과 output1+output2 데이터셋을 만든다.
# 2) 각 데이터셋으로 LoRA 모델을 학습한다.
# 3) 세 모델(베이스 / output2 / output1+output2)을 같은 output2 검증셋으로 비교한다.
#
# 사용 (SSH가 끊겨도 계속 돌게):
#   nohup bash training/scripts/run_comparison.sh > run_comparison.log 2>&1 &
#   tail -f run_comparison.log
#
#   FORCE=1 bash training/scripts/run_comparison.sh   # 기존 어댑터도 다시 학습
#
# 환경 변수로 학습 설정을 바꿀 수 있다:
#   FETCH, MODEL, EPOCHS, BATCH_SIZE, GRAD_ACCUM, LR, LORA_R, LORA_ALPHA,
#   LORA_DROPOUT, MAX_LENGTH, MIN_PIXELS, MAX_PIXELS, DTYPE, ATTN,
#   VAL_SIZE, OUT2_DIR, OUT12_DIR, EVAL_DIR, EVAL_ARGS
#
# 서버 보호 설정:
#   STOP_AI_SERVER  1이면 실행 중인 AI 서버(systemd)를 잠시 끄고 끝나면 다시 켠다 (기본 1)
#   AI_SERVICE      AI 서버 systemd 이름 (기본 fgs-ai)
#   MIN_FREE_GB     시작 전에 필요한 여유 메모리 GB, 부족하면 시작하지 않음 (기본 20)
#   MIN_DISK_GB     시작 전에 필요한 여유 디스크 GB (기본 10)
#
# 기본값은 DGX Spark(CUDA, GB10, LXC 컨테이너 RAM 32GB) 기준이다 (bf16, sdpa).
#
# 16GB VRAM(예: Radeon RX 9070, ROCm gfx1201)에서는:
#   DTYPE=float16 MAX_LENGTH=4096 MAX_PIXELS=401408 GRAD_ACCUM=16 \
#     bash training/scripts/run_comparison.sh

set -euo pipefail

cd "$(dirname "$0")/../.."

MODEL="${MODEL:-Qwen/Qwen3-VL-4B-Instruct}"
OUT2_DIR="${OUT2_DIR:-training/outputs/fgs-output2}"
OUT12_DIR="${OUT12_DIR:-training/outputs/fgs-output1-output2}"
EVAL_DIR="${EVAL_DIR:-training/eval_results}"
VAL_SIZE="${VAL_SIZE:-40}"
FORCE="${FORCE:-0}"
DTYPE="${DTYPE:-bfloat16}"
ATTN="${ATTN:-sdpa}"
MIN_PIXELS="${MIN_PIXELS:-401408}"
MAX_PIXELS="${MAX_PIXELS:-1003520}"

STOP_AI_SERVER="${STOP_AI_SERVER:-1}"
AI_SERVICE="${AI_SERVICE:-fgs-ai}"
MIN_FREE_GB="${MIN_FREE_GB:-20}"
MIN_DISK_GB="${MIN_DISK_GB:-10}"

log() { echo "[$(date +%H:%M:%S)] $*"; }

# ---------- 0) 서버 보호 ----------

# 두 번 동시에 돌리면 메모리가 바로 부족해진다. 이미 돌고 있으면 시작하지 않는다.
exec 9>/tmp/fgs-run-comparison.lock
if ! flock -n 9; then
  echo "이미 run_comparison.sh가 실행 중입니다. (ps aux | grep train.py 로 확인)" >&2
  exit 1
fi

# 가상환경을 안 켜고 실행했으면 프로젝트 .venv를 쓴다.
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

# LXC 컨테이너에서 import torch가 segfault 나는 문제 우회 (SERVER.md 0번).
# root가 아니거나 스크립트가 없으면 건너뛴다.
if [ -f scripts/cpu_fix.sh ] && [ "$(id -u)" = "0" ]; then
  sh scripts/cpu_fix.sh || log "[WARN] cpu_fix.sh 실패, 계속 진행"
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}"
export TOKENIZERS_PARALLELISM=false
# nohup으로 파일에 쓸 때도 로그가 바로바로 찍히게 (tail -f로 실시간 확인)
export PYTHONUNBUFFERED=1
# GPU 메모리 단편화를 줄여 OOM 가능성을 낮춘다.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# 메모리가 부족해지면 SSH, cloudflared 대신 이 학습이 먼저 종료되도록 한다.
echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true

# 학습 중에는 AI 서버를 내린다 (모델이 메모리를 9GB 이상 차지함). 끝나거나 중간에 실패해도 다시 켠다.
restart_ai=0
if [ "$STOP_AI_SERVER" = "1" ] && command -v systemctl >/dev/null 2>&1 \
   && systemctl is-active --quiet "$AI_SERVICE" 2>/dev/null; then
  log "[SAFE] $AI_SERVICE 중지 (끝나면 다시 시작)"
  systemctl stop "$AI_SERVICE"
  restart_ai=1
  sleep 3
fi

cleanup() {
  status=$?
  if [ "$restart_ai" = "1" ]; then
    log "[SAFE] $AI_SERVICE 다시 시작"
    systemctl start "$AI_SERVICE" || log "[WARN] $AI_SERVICE 시작 실패, 직접 확인 필요"
  fi
  if [ "$status" -ne 0 ]; then
    log "[FAIL] 종료 코드 $status. 메모리 부족이면 MAX_LENGTH/MAX_PIXELS를 낮추거나 GRAD_ACCUM을 올린다."
  fi
}
trap cleanup EXIT

# 여유 메모리·디스크 확인
free_gb=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
disk_gb=$(df -Pk . | awk 'NR == 2 {print int($4 / 1048576)}')
log "[CHECK] 여유 메모리 ${free_gb}GB, 여유 디스크 ${disk_gb}GB, CPU ${OMP_NUM_THREADS}개"

if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
  echo "여유 메모리가 ${free_gb}GB로 부족합니다 (필요 ${MIN_FREE_GB}GB). 다른 프로세스를 정리하세요:" >&2
  ps aux --sort=-rss | head -6 >&2
  exit 1
fi
if [ "$disk_gb" -lt "$MIN_DISK_GB" ]; then
  echo "여유 디스크가 ${disk_gb}GB로 부족합니다 (필요 ${MIN_DISK_GB}GB)." >&2
  exit 1
fi

# ---------- 1) 데이터셋 ----------
# fetch_figma.py 가 만든 training/datasets/index.json 을 사용한다.
# index.json 이 없거나 새로 받고 싶으면 FETCH=1 로 실행한다.
# (training/datasets 에 figma_links.csv 또는 figma_links_2.csv 가 있어야 한다)

if [ "${FETCH:-0}" = "1" ]; then
  log "[FETCH] fetch_figma.py 로 Figma layout/image/index.json 갱신"
  (cd training/datasets && python fetch_figma.py --outdir .)
fi

python3 training/scripts/prepare_dataset.py \
  --answer-keys output2 \
  --name output2 \
  --val-size "$VAL_SIZE"

python3 training/scripts/prepare_dataset.py \
  --answer-keys output output2 \
  --name output1_output2 \
  --val-size "$VAL_SIZE"

# ---------- 2) 학습 ----------
train_one () {
  local train_file="$1"
  local validation_file="$2"
  local output_dir="$3"

  if [ -f "$output_dir/adapter_config.json" ] && [ "$FORCE" != "1" ]; then
    log "[SKIP] 이미 학습된 어댑터가 있습니다: $output_dir (FORCE=1 이면 다시 학습)"
    return
  fi

  log "[TRAIN] $train_file -> $output_dir"

  python3 training/scripts/train.py \
    --model "$MODEL" \
    --train "$train_file" \
    --validation "$validation_file" \
    --output "$output_dir" \
    --epochs "${EPOCHS:-3}" \
    --batch-size "${BATCH_SIZE:-1}" \
    --gradient-accumulation "${GRAD_ACCUM:-8}" \
    --learning-rate "${LR:-1e-4}" \
    --lora-r "${LORA_R:-16}" \
    --lora-alpha "${LORA_ALPHA:-32}" \
    --lora-dropout "${LORA_DROPOUT:-0.05}" \
    --max-length "${MAX_LENGTH:-8192}" \
    --min-pixels "$MIN_PIXELS" \
    --max-pixels "$MAX_PIXELS" \
    --dtype "$DTYPE" \
    --attn "$ATTN"

  # 다음 학습 전에 메모리가 확실히 돌아오도록 잠깐 쉰다.
  sleep 5
}

train_one \
  training/datasets/output2/train.jsonl \
  training/datasets/output2/validation.jsonl \
  "$OUT2_DIR"

train_one \
  training/datasets/output1_output2/train.jsonl \
  training/datasets/output1_output2/validation.jsonl \
  "$OUT12_DIR"

# ---------- 3) 비교 평가 ----------
# 세 모델 모두 같은 output2 검증셋으로 평가한다.
log "[EVAL] 베이스 / output2 / output1_output2 비교"
python3 training/scripts/evaluate.py \
  --model "$MODEL" \
  --validation training/datasets/output2/validation.jsonl \
  --adapter "output2=$OUT2_DIR" \
  --adapter "output1_output2=$OUT12_DIR" \
  --dtype "$DTYPE" \
  --attn "$ATTN" \
  --min-pixels "$MIN_PIXELS" \
  --max-pixels "$MAX_PIXELS" \
  --output "$EVAL_DIR" \
  ${EVAL_ARGS:-}

log "[DONE] 결과: $EVAL_DIR/report.md"
