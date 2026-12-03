"""Script Hyperparameter Tuning Otomatis (Evolutionary Search) untuk YOLOv8 APD 9 Kelas.

Menjalankan pencarian kombinasi hyperparameter terbaik (`lr0`, `cls`, `box`, `mosaic`,
`mixup`, `scale`, `hsv_*`, dll.) secara otomatis pada dataset APD 9 kelas, lalu menyimpan
`best_hyperparameters.yaml` yang langsung bisa dipakai oleh `src/training/train.py --hyp ...`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train import pick_default_dataset, resolve_dataset_config
RUNS_DIR = PROJECT_ROOT / "runs" / "detect"


def main():
    parser = argparse.ArgumentParser(
        description="Hyperparameter Tuning otomatis YOLOv8 untuk dataset APD 9 kelas."
    )
    parser.add_argument("--data", default=None, help="Path ke data.yaml.")
    parser.add_argument("--model", default="yolov8s.pt", help="Model dasar untuk tuning (default: yolov8s.pt).")
    parser.add_argument("--iterations", type=int, default=15, help="Jumlah iterasi mutasi hyperparameter.")
    parser.add_argument("--epochs", type=int, default=25, help="Epoch per iterasi tuning.")
    parser.add_argument("--imgsz", type=int, default=640, help="Ukuran gambar saat tuning (640 agar cepat).")
    parser.add_argument("--batch", type=int, default=12, help="Batch size saat tuning.")
    parser.add_argument("--name", default="tune_apd_9class", help="Nama folder output di runs/detect/.")
    args = parser.parse_args()

    chosen_dataset = args.data or pick_default_dataset()
    data = resolve_dataset_config(chosen_dataset)

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    resolved_yaml = RUNS_DIR / f"{args.name}_data.yaml"
    with resolved_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    # Ruang pencarian khusus masalah APD (fokus ke lr0, bobot cls loss, scale, dan mixup)
    search_space = {
        "lr0": (1e-4, 5e-3),
        "lrf": (0.01, 0.2),
        "weight_decay": (1e-5, 1e-3),
        "warmup_epochs": (2.0, 5.0),
        "box": (5.0, 10.0),
        "cls": (0.6, 2.0),
        "hsv_h": (0.0, 0.03),
        "hsv_s": (0.3, 0.8),
        "hsv_v": (0.2, 0.6),
        "degrees": (0.0, 10.0),
        "translate": (0.05, 0.2),
        "scale": (0.3, 0.75),
        "mosaic": (0.7, 1.0),
        "mixup": (0.0, 0.2),
    }

    print("=" * 70)
    print("HYPERPARAMETER TUNING YOLOv8 - APD 9 KELAS")
    print("=" * 70)
    print(f"Dataset    : {chosen_dataset}")
    print(f"Model      : {args.model}")
    print(f"Iterasi    : {args.iterations} x {args.epochs} epochs")
    print(f"Output     : {RUNS_DIR / args.name}")
    print("-" * 70)

    model = YOLO(args.model)
    model.tune(
        data=str(resolved_yaml),
        epochs=args.epochs,
        iterations=args.iterations,
        optimizer="AdamW",
        space=search_space,
        imgsz=args.imgsz,
        batch=args.batch if use_cuda else 4,
        device=device,
        workers=0,
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=False,
        plots=True,
        save=False,
        val=True,
    )

    best_hyp = RUNS_DIR / args.name / "best_hyperparameters.yaml"
    print("\nTuning selesai!")
    print(f"File hyperparameter terbaik: {best_hyp}")
    print("Jalankan training penuh dengan perintah:")
    print(f"  python src/training/train.py --hyp runs/detect/{args.name}/best_hyperparameters.yaml")


if __name__ == "__main__":
    main()
