from pathlib import Path
import torch
import yaml
from ultralytics import YOLO

# ============================================================
# PENGATURAN TRAINING BASELINE
# Ubah konfigurasi di bagian ini saja.
# ============================================================
DATASET_CONFIG = "configs/datasets/construction_ppe.yaml"
MODEL_NAME = "yolov8n.pt"
EPOCHS = 100
PATIENCE = 20
IMAGE_SIZE = 640
BATCH_GPU = 16
BATCH_CPU = 4
WORKERS = 0  # Aman untuk Windows; bisa dinaikkan setelah stabil.
SEED = 42
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "runs" / "detect"


def resolve_dataset_config(config_relative_path: str) -> dict:
    """Baca YAML dan ubah path dataset menjadi absolut berbasis root project."""
    config_path = (PROJECT_ROOT / config_relative_path).resolve()

    if not config_path.is_file():
        raise FileNotFoundError(
            f"File konfigurasi dataset tidak ditemukan:\n{config_path}\n"
            "Pastikan struktur configs/datasets/construction_ppe.yaml benar."
        )

    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    if "path" not in data:
        raise ValueError("Konfigurasi YAML belum memiliki properti 'path'.")
    if "train" not in data or "val" not in data:
        raise ValueError("YAML wajib memiliki path 'train' dan 'val'.")

    dataset_root = Path(data["path"])
    if not dataset_root.is_absolute():
        # Path relatif di YAML dihitung dari root project, bukan working directory.
        dataset_root = (PROJECT_ROOT / dataset_root).resolve()

    data["path"] = str(dataset_root)

    # Validasi folder gambar dan label sebelum YOLO mulai training.
    required_dirs = [
        dataset_root / data["train"],
        dataset_root / data["val"],
        dataset_root / "labels" / "train",
        dataset_root / "labels" / "val",
    ]
    missing = [str(folder) for folder in required_dirs if not folder.is_dir()]
    if missing:
        details = "\n".join(f" - {folder}" for folder in missing)
        raise FileNotFoundError(
            "Struktur dataset belum lengkap. Folder berikut tidak ditemukan:\n"
            f"{details}\n\n"
            "Pastikan dataset memakai format YOLO dan susunan images/ serta labels/."
        )

    names = data.get("names")
    if not names:
        raise ValueError("Daftar kelas 'names' pada YAML kosong atau tidak ditemukan.")

    return data


def main():
    print("=" * 60)
    print("TRAINING SISTEM MONITORING APD - YOLOv8")
    print("=" * 60)
    print(f"Root project : {PROJECT_ROOT}")
    print(f"Konfigurasi  : {DATASET_CONFIG}")

    data = resolve_dataset_config(DATASET_CONFIG)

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

    model = YOLO(MODEL_NAME)

    # Ultralytics 8.4.215 mengharapkan lokasi file YAML (str/Path),
    # bukan dictionary Python. Simpan konfigurasi yang path-nya sudah
    # dibuat absolut ke YAML sementara, lalu berikan path YAML ke YOLO.
    resolved_config_path = RUNS_DIR / "construction_ppe_resolved.yaml"
    resolved_config_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)

    print(f"Dataset YAML : {resolved_config_path}")

    model.train(
        data=str(resolved_config_path),
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMAGE_SIZE,
        batch=batch,
        device=device,
        workers=WORKERS,
        project=str(RUNS_DIR),
        name="construction_ppe_yolov8n",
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
    print(f"Periksa hasil di: {RUNS_DIR / 'construction_ppe_yolov8n'}")
    print("Bobot terbaik: runs/detect/construction_ppe_yolov8n/weights/best.pt")


if __name__ == "__main__":
    main()
