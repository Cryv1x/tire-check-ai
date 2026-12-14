"""
Обучение v2 — после пересборки сплита.

Что изменилось по сравнению с train.py (v1, 78.15%):
  1. Сплит пересобран: серия IMG_* теперь 127 в train / 32 в val
     (в v1 было 30 / 129 — модель не изучала этот стиль съёмки).
  2. Разрешение 224 -> 448: трещины — тонкие линии, на 224 они терялись.
  3. 10 -> 30 эпох, cos_lr, patience: v1 был НЕ дообучен
     (train/loss и val/loss ещё падали, top1 ещё рос).
  4. mixup=0.1 для обобщения.

Обучение идёт С НУЛЯ (yolov8n-cls.pt), а не с best.pt — иначе веса v1
«помнили» часть новых val-снимков и точность была бы завышена.

Запуск:
    venv\\Scripts\\python.exe train_v2.py
"""

import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

# --------------------------- НАСТРОЙКИ ---------------------------
ROOT = Path(__file__).resolve().parent

BASE_MODEL = "yolov8n-cls.pt"          # с нуля, предобучена на ImageNet
DATA_DIR = ROOT / "dataset"            # train/ + val/ (новый сплит)

EPOCHS = 30
IMGSZ = 448
BATCH = 16
DEVICE = "cpu"
PATIENCE = 12

RUNS_DIR = ROOT / "runs" / "classify"
RUN_NAME = "tire_wear_v2"

BEST_DST = ROOT / "best_v2.pt"
# -----------------------------------------------------------------


def main() -> int:
    print("=" * 64)
    print("Классификация износа шин — v2")
    print("=" * 64)
    print(f"Датасет : {DATA_DIR}")
    print(f"Модель  : {BASE_MODEL} (с нуля)")
    print(f"Эпох    : {EPOCHS}   imgsz={IMGSZ}   batch={BATCH}   device={DEVICE}")
    print(f"cos_lr  : True      patience={PATIENCE}   mixup=0.1")
    print("-" * 64)

    for split in ("train", "val"):
        p = DATA_DIR / split
        if not p.is_dir():
            print(f"[!] Нет папки: {p}", file=sys.stderr)
            return 1
        classes = sorted(d.name for d in p.iterdir() if d.is_dir())
        counts = {
            c: sum(1 for f in (p / c).iterdir() if f.is_file()) for c in classes
        }
        print(f"{split:6s}: {counts}")

    print("-" * 64)
    print("Загрузка модели (с нуля)...")
    model = YOLO(BASE_MODEL)

    print("Старт обучения v2...")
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
    print("ОБУЧЕНИЕ v2 ЗАВЕРШЕНО")
    print("=" * 64)

    if not best_src.exists():
        print(f"[!] Не найден вес: {best_src}", file=sys.stderr)
        return 1

    shutil.copy2(best_src, BEST_DST)
    print(f"Веса скопированы: {BEST_DST}")

    top1 = top5 = None
    try:
        rd = results.results_dict
        top1 = rd.get("metrics/accuracy_top1")
        top5 = rd.get("metrics/accuracy_top5")
    except Exception:  # noqa: BLE001
        pass

    if top1 is None:
        csv_path = run_dir / "results.csv"
        if csv_path.exists():
            import pandas as pd

            df = pd.read_csv(csv_path, skipinitialspace=True)
            col = [c for c in df.columns if "top1" in c.lower()]
            if col:
                top1 = float(df[col[-1]].dropna().iloc[-1])

    print("-" * 64)
    if top1 is not None:
        print(f"ТОЧНОСТЬ v2 (top-1, новый val): {top1:.4f}  = {top1 * 100:.2f}%")
        print("Эталон v1 (старый сломанный сплит): 0.7815 = 78.15%")
        if top1 > 0.7815:
            print(f">>> РОСТ: +{(top1 - 0.7815) * 100:.2f} п.п.")
    else:
        print("Точность не найдена — см. results.csv")

    if top5 is not None:
        print(f"top-5: {top5:.4f}  = {top5 * 100:.2f}%")

    print(f"Графики      : {run_dir / 'results.png'}")
    print(f"Матрица ошибок: {run_dir / 'confusion_matrix.png'}")
    print(f"Лучшие веса  : {BEST_DST}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
