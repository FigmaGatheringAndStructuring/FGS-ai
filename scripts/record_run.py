"""학습 로그(train.log)를 읽어 RESULT.md에 실험 결과를 한 단락씩 추가한다.

    python scripts/record_run.py --name run2-lr1e-4 --log train.log --note "학습률 1e-4로 재학습"

하는 일
- train.sh에서 모델, 학습률, epoch, LoRA 설정 등을 읽는다
- train.log의 {'loss': ...} 줄을 모아 loss 변화, eval_loss, 학습 시간을 정리한다
- results/<name>/ 에 train.log 사본, loss.csv(그래프용), train.sh 사본을 저장한다
- RESULT.md 맨 아래에 결과 단락을 추가한다
"""

from __future__ import annotations

import argparse
import ast
import csv
import re
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FLAGS = {
    "--model": "모델",
    "--learning-rate": "학습률",
    "--epochs": "epoch",
    "--batch-size": "배치",
    "--gradient-accumulation": "gradient accumulation",
    "--lora-r": "LoRA r",
    "--lora-alpha": "LoRA alpha",
    "--lora-dropout": "LoRA dropout",
    "--max-length": "max length",
}


def read_train_sh(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    found = {}
    for flag in FLAGS:
        m = re.search(rf"{re.escape(flag)}\s+(\S+)", text)
        if m:
            found[flag] = m.group(1).rstrip("\\")
    return found


def read_log(path: Path) -> tuple[list[dict], dict, dict]:
    """(step별 train 기록, 마지막 eval 기록, 최종 요약)"""
    steps, evals, summary = [], {}, {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        # tqdm 진행바가 같은 줄에 붙어 있을 수 있으니 {..} 부분만 꺼낸다
        for chunk in re.findall(r"\{'[^{}]*\}", line):
            try:
                d = {k: float(v) for k, v in ast.literal_eval(chunk).items()}
            except (ValueError, SyntaxError):
                continue
            if "loss" in d:
                steps.append(d)
            elif "eval_loss" in d:
                evals = d
            elif "train_runtime" in d:
                summary = d
    return steps, evals, summary


def fmt(v: float | None, digits: int = 3) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="실험 이름 (예: run2-lr1e-4)")
    ap.add_argument("--log", default="train.log")
    ap.add_argument("--train-sh", default=str(ROOT / "training/scripts/train.sh"))
    ap.add_argument("--note", default="", help="이 실험에서 바꾼 것, 관찰한 것")
    ap.add_argument("--result", default=str(ROOT / "RESULT.md"))
    args = ap.parse_args()

    log = Path(args.log)
    steps, evals, summary = read_log(log)
    if not steps:
        raise SystemExit(f"{log}에서 loss 기록을 찾지 못했습니다")
    settings = read_train_sh(Path(args.train_sh))

    out_dir = ROOT / "results" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(log, out_dir / "train.log")
    shutil.copy(args.train_sh, out_dir / "train.sh")
    with open(out_dir / "loss.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "epoch", "loss", "learning_rate", "grad_norm"])
        for i, s in enumerate(steps, 1):
            w.writerow([i, s.get("epoch"), s.get("loss"), s.get("learning_rate"), s.get("grad_norm")])

    losses = [s["loss"] for s in steps]
    k = max(1, len(losses) // 5)  # 처음·마지막 구간 평균 (한 step 값은 흔들림이 큼)
    first_avg, last_avg = sum(losses[:k]) / k, sum(losses[-k:]) / k
    max_lr = max(s.get("learning_rate", 0) for s in steps)

    rows = [(label, settings.get(flag, "-")) for flag, label in FLAGS.items()]
    lines = [
        f"\n## {args.name}",
        "",
        f"- 기록 시각: {datetime.now():%Y-%m-%d %H:%M}",
        f"- 메모: {args.note or '-'}",
        f"- 파일: `results/{args.name}/` (train.log, loss.csv, train.sh)",
        "",
        "| 설정 | 값 |",
        "|---|---|",
        *[f"| {a} | {b} |" for a, b in rows],
        "",
        "| 결과 | 값 |",
        "|---|---|",
        f"| 기록된 step 수 | {len(steps)} |",
        f"| 실제 최대 학습률 | {max_lr:.3g} |",
        f"| train loss 처음 {k} step 평균 | {fmt(first_avg)} |",
        f"| train loss 마지막 {k} step 평균 | {fmt(last_avg)} |",
        f"| 감소량 | {fmt(first_avg - last_avg)} ({(first_avg - last_avg) / first_avg * 100:.1f}%) |",
        f"| train loss 최저 | {fmt(min(losses))} |",
        f"| 최종 train_loss (평균) | {fmt(summary.get('train_loss'))} |",
        f"| eval_loss | {fmt(evals.get('eval_loss'))} |",
        f"| 학습 시간 | {fmt(summary.get('train_runtime'), 1)}초 |",
        f"| 처리량 | {fmt(summary.get('train_samples_per_second'), 2)} samples/s |",
        "",
        "결과 비교 (기본 모델 vs 이 어댑터, 같은 검증 보드):",
        "",
        "| 검증 보드 | 기본 모델 | LoRA | 비고 |",
        "|---|---|---|---|",
        "| | | | |",
        "",
    ]

    result = Path(args.result)
    if not result.exists():
        result.write_text("# 학습 결과\n", encoding="utf-8")
    with open(result, "a", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"RESULT.md에 '{args.name}' 추가, 파일은 {out_dir}")


if __name__ == "__main__":
    main()
