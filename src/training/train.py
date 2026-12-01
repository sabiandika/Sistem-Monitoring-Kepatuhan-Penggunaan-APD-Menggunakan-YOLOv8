from pathlib import Path
import torch
import yaml
from ultralytics import YOLO

# ============================================================
# PENGATURAN EKSPERIMEN TRAINING 9 KELAS
# ============================================================
DATASET_CONFIG = "datasets/processed/construction-ppe-9class/data.yaml"
MODEL_NAME = "yolov8n.pt"

EPOCHS = 70
PATIENCE = 15
IMAGE_SIZE = 640
BATCH_GPU = 16
BATCH_CPU = 4
WORKERS = 0
SEED = 42

# Nama eksperimen harus berbeda dari baseline 12 kelas.
EXPERIMENT_NAME = "construction_ppe_9class_yolov8n_e70"
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "runs" / "detect"
EXPECTED_CLASSES = [
    "Person", "helmet", "no_helmet", "vest", "no_vest",
    "gloves", "no_gloves", "boots", "no_boots",
]


def resolve_dataset_config(config_relative_path):
    config_path = Path(config_relative_path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config_path = config_path.resolve()

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Dataset YAML tidak ditemukan:\n{config_path}\n"
            "Jalankan preprocessing atau periksa lokasi dataset."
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


def main():
    print("=" * 65)
    print("TRAINING SISTEM MONITORING APD - YOLOv8n - 9 KELAS")
    print("=" * 65)

    data = resolve_dataset_config(DATASET_CONFIG)
    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    batch = BATCH_GPU if use_cuda else BATCH_CPU

    print(f"Dataset      : {data['path']}")
    print(f"Model        : {MODEL_NAME}")
    print(f"Epoch maks.  : {EPOCHS}")
    print(f"Patience     : {PATIENCE}")
    print(f"Image size   : {IMAGE_SIZE}")
    print(f"Device       : {torch.cuda.get_device_name(0) if use_cuda else 'CPU'}")
    print(f"Batch        : {batch}")
    print(f"Workers      : {WORKERS}")
    print(f"Seed         : {SEED}")
    if use_cuda:
        print(f"CUDA runtime : {torch.version.cuda}")
    else:
        print("CUDA tidak terdeteksi. Training akan berjalan menggunakan CPU.")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    resolved_yaml = RUNS_DIR / f"{EXPERIMENT_NAME}_data.yaml"
    with resolved_yaml.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)

    print(f"YAML training: {resolved_yaml}")
    print(f"Output       : {RUNS_DIR / EXPERIMENT_NAME}")
    print("-" * 65)

    model = YOLO(MODEL_NAME)
    model.train(
        data=str(resolved_yaml),   # Ultralytics menerima path YAML.
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMAGE_SIZE,
        batch=batch,
        device=device,
        workers=WORKERS,
        project=str(RUNS_DIR),
        name=EXPERIMENT_NAME,
        exist_ok=False,            # Hindari menimpa eksperimen sebelumnya.
        plots=True,
        save=True,
        verbose=True,
        seed=SEED,
        pretrained=True,
        amp=use_cuda,
        cache=False,
        close_mosaic=10,
        cos_lr=True,
    )

    print("\nTraining selesai.")
    print(f"Folder hasil: {RUNS_DIR / EXPERIMENT_NAME}")
    print(f"Bobot terbaik: {RUNS_DIR / EXPERIMENT_NAME / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
