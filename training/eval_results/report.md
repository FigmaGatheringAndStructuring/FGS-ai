# 모델 비교 결과

- 검증 데이터: `/home/jyk09/FGS-ai/training/datasets/output2/validation.jsonl`
- 검증 샘플 수: 40
- 베이스 모델: `Qwen/Qwen3-VL-4B-Instruct`
- 생성 설정: greedy=True, max_new_tokens=2048
- BERTScore 모델: `bert-base-multilingual-cased`
- Semantic Similarity 모델: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

| 모델 | ROUGE-L F1 | Δ vs base | Token F1 | BERTScore P | BERTScore R | BERTScore F1 | Semantic | Exact Match | 길이 비율 | 초/샘플 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 0.2332 | +0.0000 | 0.2562 | 0.6489 | 0.7650 | 0.7017 | 0.6641 | 0.0000 | 4.066 | 91.87 |
| output2 | 0.2319 | -0.0012 | 0.2554 | 0.6481 | 0.7641 | 0.7009 | 0.6674 | 0.0000 | 4.055 | 102.14 |
| output1_output2 | 0.2338 | +0.0007 | 0.2581 | 0.6503 | 0.7646 | 0.7024 | 0.6687 | 0.0000 | 3.991 | 100.68 |

ROUGE-L F1 기준 최고 모델: **output1_output2**

## 샘플별 결과

각 모델의 예측/정답 전문은 `predictions_<모델>.jsonl` 에 저장됩니다.
