from pathlib import Path
import torch
import yaml
from ultralytics import YOLO

# ============================================================
# PENGATURAN TRAINING MODEL 9 KELAS
# Ubah konfigurasi di bagian ini saja.
# ============================================================
DATASET_CONFIG = "datasets/processed/construction-ppe-9class/data.yaml"
MODEL_NAME = "yolov8n.pt"
EPOCHS = 70
PATIENCE = 15
IMAGE_SIZE = 640
BATCH_GPU = 16
BATCH_CPU = 4
WORKERS = 0  # Aman untuk Windows; bisa dinaikkan setelah stabil.
SEED = 42
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "runs" / "detect"
EXPERIMENT_NAME = "construction_ppe_9class_yolov8n_e70"


def resolve_dataset_config(config_relative_path: str) -> tuple[dict, Path]:
    """Baca YAML, resolve root dataset, dan validasi folder train/val."""
    config_path = Path(config_relative_path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config_path = config_path.resolve()

    if not config_path.is_file():
        raise FileNotFoundError(
            f"File konfigurasi dataset tidak ditemukan:\n{config_path}\n"
            "Jalankan src/data/prepare_dataset.py terlebih dahulu."
        )

    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    if "path" not in data or "train" not in data or "val" not in data:
        raise ValueError("YAML wajib memiliki 'path', 'train', dan 'val'.")

    dataset_root = Path(data["path"])
    if not dataset_root.is_absolute():
        # Path relatif pada YAML dihitung dari lokasi file YAML.
        dataset_root = (config_path.parent / dataset_root).resolve()

    data["path"] = str(dataset_root)

    required_dirs = [
        dataset_root / data["train"],
        dataset_root / data["val"],
        dataset_root / "labels" / "train",
        dataset_root / "labels" / "val",
    ]
    missing = [folder for folder in required_dirs if not folder.is_dir()]
    if missing:
        details = "\n".join(f" - {folder}" for folder in missing)
        raise FileNotFoundError(
            "Struktur dataset belum lengkap. Folder berikut tidak ditemukan:\n"
            f"{details}"
        )

    names = data.get("names")
    if not names:
        raise ValueError("Daftar kelas 'names' pada YAML kosong.")

    return data, config_path


def main():
    print("=" * 60)
    print("TRAINING SISTEM MONITORING APD - YOLOv8")
    print("=" * 60)
    print(f"Root project : {PROJECT_ROOT}")
    print(f"Konfigurasi  : {DATASET_CONFIG}")

    data, config_path = resolve_dataset_config(DATASET_CONFIG)

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    batch = BATCH_GPU if use_cuda else BATCH_CPU

    print(f"Dataset      : {data['path']}")
    print(f"Model        : {MODEL_NAME}")
    print(f"Epoch        : {EPOCHS}")
    print(f"Patience     : {PATIENCE}")
    print(f"Image size   : {IMAGE_SIZE}")
    print(f"Device       : {torch.cuda.get_device_name(0) if use_cuda else 'CPU'}")
    print(f"Batch        : {batch}")
    print("-" * 60)

    if use_cuda:
        print(f"CUDA version : {torch.version.cuda}")
    else:
        print("PERINGATAN: CUDA tidak terdeteksi. Training akan memakai CPU.")

    # Simpan YAML sementara dengan path dataset absolut.
    # Ultralytics 8.4.x menerima path file YAML, bukan dictionary.
    resolved_config_path = RUNS_DIR / f"{EXPERIMENT_NAME}_data.yaml"
    resolved_config_path.parent.mkdir(parents=True, exist_ok=True)

    with resolved_config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)

    print(f"Dataset YAML : {resolved_config_path}")

    model = YOLO(MODEL_NAME)
    model.train(
        data=str(resolved_config_path),
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMAGE_SIZE,
        batch=batch,
        device=device,
        workers=WORKERS,
        project=str(RUNS_DIR),
        name=EXPERIMENT_NAME,
        exist_ok=True,
        plots=True,
        save=True,
        verbose=True,
        seed=SEED,
        pretrained=True,
        amp=use_cuda,
        cache=False,
    )

    print("\nTraining selesai.")
    print(f"Periksa hasil di: {RUNS_DIR / EXPERIMENT_NAME}")
    print(
        "Bobot terbaik: "
        f"runs/detect/{EXPERIMENT_NAME}/weights/best.pt"
    )


if __name__ == "__main__":
    main()
