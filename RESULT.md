# 학습 결과

Qwen3-VL LoRA 파인튜닝 실험 기록. 보고서에 그대로 옮겨 쓸 수 있게 실험마다 한 단락씩 남긴다.

## 기록하는 방법

학습이 끝나면 서버에서 실행한다. `train.sh`의 설정과 `train.log`의 loss를 읽어 아래에 단락을 추가하고,
`results/<이름>/`에 로그·loss.csv(그래프용)·train.sh 사본을 저장한다.

```bash
python scripts/record_run.py --name run2-lr1e-4 --log train.log --note "학습률을 1e-4로 올려 재학습"
```

그다음 단락 맨 아래의 비교표에 기본 모델과 어댑터의 생성 결과를 직접 적는다.

```bash
# 같은 검증 보드로 (validation.jsonl에 있는 보드만 사용)
python scripts/smoke_test.py --image training/datasets/image/<번호>.png --out results/<이름>/base_<번호>.md   # QWEN_LORA_MODEL_ID 비움
python scripts/smoke_test.py --image training/datasets/image/<번호>.png --out results/<이름>/lora_<번호>.md   # QWEN_LORA_MODEL_ID 지정
```

## 공통 조건

| 항목 | 값 |
|---|---|
| 하드웨어 | NVIDIA DGX Spark (GB10), LXC 컨테이너 vCPU 8 / RAM 32GB (GPU와 메모리 공유) |
| 소프트웨어 | PyTorch 2.14.1+cu130, attention: sdpa |
| 데이터 | 피그마 보드 100개 → 학습 90 / 검증 10 (`training/datasets/`) |
| 입력 형식 | 서비스와 같은 시스템 프롬프트 + 요소 목록 + 보드 이미지 |
| 이미지 크기 | min_pixels 401,408 / max_pixels 1,003,520 |
| 방식 | LoRA (r 16, alpha 32, dropout 0.05), bf16, gradient checkpointing |

## 실험 요약

| 실험 | 모델 | 학습률 | epoch | 최종 train_loss | eval_loss | 시간 | 결론 |
|---|---|---|---|---|---|---|---|
| run1-lr5e-7 | 8B (train.sh 기준, 확인 필요) | 5e-7 | 3 | 2.029 | 1.926 | 482초 | 학습률이 너무 낮아 loss가 거의 변하지 않음 |
| run2 | | | | | | | |

---

## run1-lr5e-7

- 날짜: 2026-11-27
- 메모: 첫 학습. 학습률 5e-7은 LoRA에 비해 매우 낮은 값 (보통 1e-4 ~ 2e-4)
- 로그: 서버의 `train.log` (전체 로그는 `record_run.py`로 `results/run1-lr5e-7/`에 저장할 것)

| 결과 | 값 |
|---|---|
| 총 step | 36 (90샘플 ÷ (배치 1 × accumulation 8) × 3 epoch) |
| 실제 최대 학습률 (로그 후반부 기준) | 1.4e-7 이하 |
| 최종 train_loss (전체 평균) | 2.029 |
| 마지막 step loss | 1.923 |
| eval_loss | 1.926 |
| 학습 시간 | 482.1초 (0.56 samples/s) |
| 어댑터 크기 | 46MB (`adapter_model.safetensors`) |

관찰
- epoch 2~3 구간의 loss가 1.85 ~ 2.31 사이에서 오르내릴 뿐 뚜렷하게 내려가지 않는다.
- cosine 스케줄 때문에 학습률이 끝으로 갈수록 1e-9 수준까지 줄어, 사실상 가중치가 거의 바뀌지 않았다.
- 결론: 이 어댑터는 기본 모델과 결과 차이가 거의 없을 것으로 본다. 학습률을 1e-4로 올려 재학습한다.
