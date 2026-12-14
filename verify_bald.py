"""
ПРОВЕРКА ФИКСА БАГА: лысая шина больше не уходит в normal.

Баг v2: в исходном датасете класс cracked состоял только из фото с
трещинами, поэтому абсолютно лысая шина (гладкий протектор) получала
normal ≈ 98.8%.

Скрипт прогоняет ВСЕ лысые фото из val (модель их не видела при
обучении) и считает, какой доле модель теперь ставит cracked.
"""

import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "best.pt"
IMGSZ = 448

# лысые, которых модель НЕ видела при обучении (val)
VAL_BALD = sorted((ROOT / "dataset" / "val" / "cracked").glob("bald_*"))
# и для справки — лысые из train
TRAIN_BALD = sorted((ROOT / "dataset" / "train" / "cracked").glob("bald_*"))


def run(model: YOLO, files, title: str) -> float:
    if not files:
        print(f"{title}: нет файлов")
        return 0.0
    results = model.predict(
        source=[str(f) for f in files],
        imgsz=IMGSZ, device="cpu", workers=0, verbose=False,
    )
    names = results[0].names
    ok = 0
    wrong = []
    for f, res in zip(files, results):
        top = names[int(res.probs.top1)]
        conf = float(res.probs.top1conf) * 100
        if top == "cracked":
            ok += 1
        else:
            wrong.append((f.name, conf))
    acc = ok / len(files) * 100
    print("-" * 64)
    print(f"{title}: {ok}/{len(files)} = {acc:.1f}% отнесено к 'cracked'")
    if wrong:
        print("  ошибки (ушли в normal):")
        for n, c in wrong:
            print(f"    {n}  -> normal {c:.1f}%")
    return acc


def main() -> int:
    if not MODEL.exists():
        print(f"[!] нет весов: {MODEL}", file=sys.stderr)
        return 1

    model = YOLO(str(MODEL))
    print("=" * 64)
    print("ПРОВЕРКА: лысые шины -> класс cracked")
    print(f"модель: {MODEL.name}   imgsz={IMGSZ}")
    print("=" * 64)

    val_acc = run(model, VAL_BALD, "VAL (модель не видела при обучении)")
    run(model, TRAIN_BALD, "TRAIN (для справки)")

    print("-" * 64)
    if val_acc >= 90:
        print(f">>> БАГ ИСПРАВЛЕН: {val_acc:.1f}% лысых в val распознаны как брак")
    elif val_acc >= 70:
        print(f"~ ЧАСТИЧНО: {val_acc:.1f}% — лучше, чем было, но есть потери")
    else:
        print(f"<<< БАГ НЕ ИСПРАВЛЕН: только {val_acc:.1f}%")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
