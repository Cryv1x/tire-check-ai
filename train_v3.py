"""
Обучение v3 — после добавления ЛЫСЫХ (стёртых) шин в класс cracked.

Почему v2 (98.54%) ловил баг: в исходном датасете класс cracked состоял
только из фото с ТРЕЩИНАМИ. Абсолютно лысая шина без рисунка протектора
модель относила к normal (98.8%).

Что изменилось:
  1. +94 фото лысых/изношенных шин в класс cracked (сплит 80/20),
     отобраны вручную из 850 кандидатов (Bing/Openverse/Commons),
     дедуплицированы по dHash, отсеяны инфографики и аннотации.
  2. Старт с best.pt (веса v2), а не с нуля: v2 обучалась ТОЛЬКО на
     images из dataset/train, а все val-файлы v3 — новые (модель их
     не видела), поэтому утечки нет. Старт с нуля за 25 эпох на CPU
     не успел бы догнать 98%.
  3. 25 эпох, patience=10 — дообучение идёт быстрее, чем с нуля.

Запуск:
    venv\\Scripts\\python.exe -u train_v3.py
"""

import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

# --------------------------- НАСТРОЙКИ ---------------------------
ROOT = Path(__file__).resolve().parent

BASE_MODEL = ROOT / "best.pt"           # веса v2 (98.54%)
DATA_DIR = ROOT / "dataset"             # train/ + val/ (с лысыми)

EPOCHS = 25
IMGSZ = 448
BATCH = 16
DEVICE = "cpu"
PATIENCE = 10

RUNS_DIR = ROOT / "runs" / "classify"
RUN_NAME = "tire_wear_v3"

BEST_DST = ROOT / "best_v3.pt"
# -----------------------------------------------------------------


def count_classes(split_dir: Path) -> dict:
    out = {}
    for c in sorted(d.name for d in split_dir.iterdir() if d.is_dir()):
        out[c] = sum(1 for f in (split_dir / c).iterdir() if f.is_file())
    return out


def evaluate(model: YOLO, split_dir: Path) -> None:
    """Матрица ошибок и recall по классам на val — проверка фикса бага."""
    labels, preds = [], []
    files = []
    for cls_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
        for f in sorted(cls_dir.iterdir()):
            if f.is_file():
                files.append((f, cls_dir.name))

    # predict по списку файлов: ultralytics не заходит в подпапки сам
    results = model.predict(
        source=[str(f) for f, _ in files],
        imgsz=IMGSZ, device=DEVICE, workers=0, verbose=False,
    )
    for (_, true), res in zip(files, results):
        labels.append(true)
        preds.append(res.names[int(res.probs.top1)])

    classes = sorted(set(labels) | set(preds))
    print("-" * 64)
    print("МАТРИЦА ОШИБОК (val)")
    print("строки = факт, столбцы = предсказание")
    print("            " + "".join(f"{c:>12s}" for c in classes))
    for c in classes:
        row = [sum(1 for t, p in zip(labels, preds) if t == c and p == o)
               for o in classes]
        print(f"  {c:10s} " + "".join(f"{v:12d}" for v in row))

    print("-" * 64)
    for c in classes:
        tp = sum(1 for t, p in zip(labels, preds) if t == c and p == c)
        n = sum(1 for t in labels if t == c)
        if n:
            print(f"recall {c:10s}: {tp}/{n} = {tp / n * 100:.2f}%")

    acc = sum(1 for t, p in zip(labels, preds) if t == p) / len(labels)
    print(f"точность на val: {acc * 100:.2f}%  ({len(labels)} фото)")


def main() -> int:
    print("=" * 64)
    print("Классификация износа шин — v3 (лысые шины)")
    print("=" * 64)
    print(f"Датасет : {DATA_DIR}")
    print(f"Модель  : {BASE_MODEL.name} (старт с весов v2)")
    print(f"Эпох    : {EPOCHS}   imgsz={IMGSZ}   batch={BATCH}   device={DEVICE}")
    print(f"cos_lr  : True      patience={PATIENCE}   mixup=0.1")
    print("-" * 64)

    for split in ("train", "val"):
        p = DATA_DIR / split
        if not p.is_dir():
            print(f"[!] Нет папки: {p}", file=sys.stderr)
            return 1
        print(f"{split:6s}: {count_classes(p)}")

    if not BASE_MODEL.exists():
        print(f"[!] Нет весов: {BASE_MODEL}", file=sys.stderr)
        return 1

    print("-" * 64)
    print("Загрузка модели (веса v2)...")
    model = YOLO(str(BASE_MODEL))

    print("Старт обучения v3...")
    results = model.train(
        data=str(DATA_DIR),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=0,
        cos_lr=True,
        patience=PATIENCE,
        mixup=0.1,
        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=True,
        verbose=True,
    )

    # ---------------- ИТОГИ ----------------
    run_dir = RUNS_DIR / RUN_NAME
    best_src = run_dir / "weights" / "best.pt"

    print("=" * 64)
    print("ОБУЧЕНИЕ v3 ЗАВЕРШЕНО")
    print("=" * 64)

    if not best_src.exists():
        print(f"[!] Не найден вес: {best_src}", file=sys.stderr)
        return 1

    shutil.copy2(best_src, BEST_DST)
    print(f"Веса скопированы: {BEST_DST}")

    top1 = None
    try:
        top1 = results.results_dict.get("metrics/accuracy_top1")
    except Exception:  # noqa: BLE001
        pass
    if top1 is None:
        import pandas as pd
        csv_path = run_dir / "results.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path, skipinitialspace=True)
            col = [c for c in df.columns if "top1" in c.lower()]
            if col:
                top1 = float(df[col[-1]].dropna().iloc[-1])
    if top1 is not None:
        print(f"top-1 на последней эпохе: {top1 * 100:.2f}%")

    # повторная проверка ЛУЧШИМИ весами
    print("-" * 64)
    best_model = YOLO(str(best_src))
    evaluate(best_model, DATA_DIR / "val")

    print(f"Графики      : {run_dir / 'results.png'}")
    print(f"Матрица ошибок: {run_dir / 'confusion_matrix.png'}")
    print(f"Лучшие веса  : {BEST_DST}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
