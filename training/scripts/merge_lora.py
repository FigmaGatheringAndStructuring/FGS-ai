"""기본 Qwen3-VL 모델과 LoRA 어댑터를 하나의 모델 폴더로 합쳐 저장한다.

서비스는 QWEN_LORA_MODEL_ID만 지정해도 어댑터를 불러와 합쳐 쓰므로 이 단계는 선택이다.
합친 모델을 따로 배포하거나, 서버 시작 시간을 줄이고 싶을 때 쓴다.

    python training/scripts/merge_lora.py \
        --base Qwen/Qwen3-VL-4B-Instruct \
        --adapter training/outputs/fgs-qwen3-vl-lora \
        --out training/outputs/fgs-qwen3-vl-merged

합친 뒤 .env:
    QWEN_MODEL_ID=training/outputs/fgs-qwen3-vl-merged
    QWEN_LORA_MODEL_ID=
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", help="기본 모델 (생략하면 adapter_config.json의 값)")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu", help="cpu면 GPU 메모리를 쓰지 않는다 (기본)")
    args = ap.parse_args()

    adapter = Path(args.adapter)
    adapter_config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    trained_base = adapter_config.get("base_model_name_or_path")
    base = args.base or trained_base
    if trained_base and base != trained_base:
        print(f"주의: 어댑터는 {trained_base}로 학습됐는데 {base}에 합칩니다.")

    print(f"기본 모델 로딩: {base}")
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map=args.device)

    print(f"어댑터 적용: {adapter}")
    model = PeftModel.from_pretrained(model, str(adapter))
    model = model.merge_and_unload()

    out = Path(args.out)
    print(f"저장: {out}")
    model.save_pretrained(out, safe_serialization=True)
    AutoProcessor.from_pretrained(base).save_pretrained(out)
    print("완료")


if __name__ == "__main__":
    main()
