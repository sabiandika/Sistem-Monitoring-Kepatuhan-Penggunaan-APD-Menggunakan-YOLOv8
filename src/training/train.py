from __future__ import annotations

import argparse
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO

# ============================================================
# PENGATURAN EKSPERIMEN TRAINING 9 KELAS (IMPROVED)
# ============================================================
BALANCED_DATASET_CONFIG = "datasets/processed/construction-ppe-9class-balanced/data.yaml"
BASE_DATASET_CONFIG = "datasets/processed/construction-ppe-9class/data.yaml"

# Upgrade dari yolov8n.pt -> yolov8s.pt (kapasitas fitur objek kecil jauh lebih kuat di RTX 5060 8GB)
DEFAULT_MODEL_NAME = "yolov8s.pt"

DEFAULT_EPOCHS = 100
DEFAULT_PATIENCE = 17
DEFAULT_IMAGE_SIZE = 800
DEFAULT_BATCH_GPU = 8      # Aman untuk imgsz=800 di VRAM 8 GB (gradient accumulation otomatis ke nbs=64)
DEFAULT_BATCH_CPU = 4
DEFAULT_WORKERS = 2
DEFAULT_SEED = 42

# Nama eksperimen baru agar hasil lama di runs/detect/ TIDAK tertimpa
DEFAULT_EXPERIMENT_NAME = "construction_ppe_9class_yolov8s_improved"
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "runs" / "detect"
EXPECTED_CLASSES = [
    "Person", "helmet", "no_helmet", "vest", "no_vest",
    "gloves", "no_gloves", "boots", "no_boots",
]


def pick_default_dataset() -> str:
    if (PROJECT_ROOT / BALANCED_DATASET_CONFIG).is_file():
        return BALANCED_DATASET_CONFIG
    return BASE_DATASET_CONFIG


def resolve_dataset_config(config_relative_path: str):
    config_path = Path(config_relative_path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config_path = config_path.resolve()

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Dataset YAML tidak ditemukan:\n{config_path}\n"
            "Jalankan preprocessing atau balance_dataset terlebih dahulu."
        )

    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    for key in ("path", "train", "val", "names"):
        if key not in data:
            raise ValueError(f"Konfigurasi dataset tidak memiliki '{key}'.")

    dataset_root = Path(data["path"])
    if not dataset_root.is_absolute():
        dataset_root = (config_path.parent / dataset_root).resolve()
    data["path"] = str(dataset_root)

    names = data["names"]
    if isinstance(names, dict):
        names = [names[key] for key in sorted(names, key=lambda value: int(value))]
    if list(names) != EXPECTED_CLASSES:
        raise ValueError(
            "Urutan kelas pada YAML tidak sesuai eksperimen 9 kelas.\n"
            f"Seharusnya: {EXPECTED_CLASSES}\n"
            f"Ditemukan  : {list(names)}"
        )

    for split in ("train", "val"):
        split_path = Path(data[split])
        if not split_path.is_absolute():
            split_path = dataset_root / split_path
        if not split_path.is_dir():
            raise FileNotFoundError(f"Folder {split} tidak ditemukan: {split_path}")

    for split in ("train", "val"):
        label_dir = dataset_root / "labels" / split
        if not label_dir.is_dir():
            raise FileNotFoundError(f"Folder label {split} tidak ditemukan: {label_dir}")

    return data


def load_optional_hyp(hyp_path_str: str | None) -> dict:
    if not hyp_path_str:
        return {}
    hyp_path = Path(hyp_path_str)
    if not hyp_path.is_absolute():
        hyp_path = (PROJECT_ROOT / hyp_path).resolve()
    if not hyp_path.is_file():
        raise FileNotFoundError(f"File hyperparameter hasil tuning tidak ditemukan: {hyp_path}")
    with hyp_path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    return {k: v for k, v in loaded.items() if v is not None}


def main():
    parser = argparse.ArgumentParser(
        description="Training YOLOv8 APD 9 Kelas (Improved Hyperparameters & Anti-Class-Imbalance)."
    )
    parser.add_argument("--data", default=None, help="Path ke data.yaml (otomatis pilih balanced jika tersedia).")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Pretrained model (mis. yolov8s.pt, yolov8m.pt, yolo11s.pt).")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Jumlah maksimum epoch.")
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE, help="Early stopping patience.")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE, help="Ukuran resolusi gambar (mis. 800 atau 640).")
    parser.add_argument("--batch", type=int, default=None, help="Ukuran batch (default 8 di GPU untuk imgsz=800).")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Jumlah dataloader workers (set 0 jika Windows error shm).")
    parser.add_argument("--name", default=DEFAULT_EXPERIMENT_NAME, help="Nama folder eksperimen baru di runs/detect/.")
    parser.add_argument("--hyp", default=None, help="Opsional: path ke best_hyperparameters.yaml hasil tune.py.")
    args = parser.parse_args()

    chosen_dataset = args.data or pick_default_dataset()
    data = resolve_dataset_config(chosen_dataset)

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    batch = args.batch if args.batch is not None else (DEFAULT_BATCH_GPU if use_cuda else DEFAULT_BATCH_CPU)

    print("=" * 70)
    print("TRAINING SISTEM MONITORING APD - 9 KELAS (IMPROVED PIPELINE)")
    print("=" * 70)
    print(f"Dataset YAML : {chosen_dataset}")
    print(f"Dataset Root : {data['path']}")
    print(f"Model        : {args.model}")
    print(f"Epoch maks.  : {args.epochs} (Patience: {args.patience})")
    print(f"Image size   : {args.imgsz}")
    print(f"Device       : {torch.cuda.get_device_name(0) if use_cuda else 'CPU'}")
    print(f"Batch        : {batch}")
    print(f"Workers      : {args.workers}")
    print(f"Eksperimen   : {args.name} (Folder baru, hasil lama aman!)")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    resolved_yaml = RUNS_DIR / f"{args.name}_data.yaml"
    with resolved_yaml.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)

    # Hyperparameter default yang dioptimalkan khusus masalah APD (objek kecil + pasangan kelas mirip)
    train_kwargs = dict(
        data=str(resolved_yaml),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=batch,
        device=device,
        workers=args.workers,
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=False,            # Selalu buat folder baru, tidak menimpa eksperimen lama
        plots=True,
        save=True,
        verbose=True,
        seed=DEFAULT_SEED,
        pretrained=True,
        amp=use_cuda,
        cache=False,
        # Optimizer & LR Schedule lebih stabil untuk fine-tuning kelas mirip (boots vs no_boots)
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=5.0,
        cos_lr=True,
        close_mosaic=15,
        # Bobot loss klasifikasi dinaikkan (0.5 -> 1.0) agar model lebih tegas membedakan pakai vs tidak pakai
        box=7.5,
        cls=1.0,
        dfl=1.5,
        # Augmentasi terukur (erasing diturunkan dari 0.4 -> 0.1 agar objek APD kecil tidak terhapus kotak hitam!)
        mosaic=1.0,
        mixup=0.10,
        degrees=5.0,
        translate=0.10,
        scale=0.60,
        fliplr=0.50,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.60,
        hsv_v=0.40,
        erasing=0.10,
    )

    tuned_hyp = load_optional_hyp(args.hyp)
    if tuned_hyp:
        print(f"Memuat hyperparameter hasil tuning dari: {args.hyp}")
        train_kwargs.update(tuned_hyp)

    print("-" * 70)
    model = YOLO(args.model)
    results = model.train(**train_kwargs)

    save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else (RUNS_DIR / args.name)
    print("\nTraining selesai!")
    print(f"Folder hasil baru : {save_dir}")
    print(f"Bobot terbaik     : {save_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
