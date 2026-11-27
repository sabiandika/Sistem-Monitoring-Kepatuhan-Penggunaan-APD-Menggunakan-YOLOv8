
from pathlib import Path
import yaml
import torch
from ultralytics import YOLO

# ================= PENGATURAN UTAMA =================
# Ganti hanya baris DATASET_CONFIG jika ingin melatih dataset lain.
DATASET_CONFIG = "configs/datasets/construction_ppe.yaml"
MODEL_NAME = "yolov8n.pt"
EPOCHS = 100
PATIENCE = 20          # Early stopping jika 20 epoch tidak membaik
IMAGE_SIZE = 640
BATCH_GPU = 16
BATCH_CPU = 4
# ====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def prepare_ultralytics_data(config_file):
    config_path = (PROJECT_ROOT / config_file).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Dataset YAML tidak ditemukan: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    dataset_root = Path(data.get("path", "."))
    if not dataset_root.is_absolute():
        dataset_root = (config_path.parent / dataset_root).resolve()

    # Berikan path absolut agar tidak bergantung pada lokasi folder Ultralytics.
    data["path"] = str(dataset_root)
    return data, config_path

def main():
    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    batch = BATCH_GPU if use_cuda else BATCH_CPU

    print("=" * 55)
    print("PPE YOLOv8 TRAINING")
    print("=" * 55)
    print(f"Dataset config : {DATASET_CONFIG}")
    print(f"Model          : {MODEL_NAME}")
    print(f"Epoch maksimum : {EPOCHS}")
    print(f"Early stopping : patience={PATIENCE}")
    print(f"Device         : {'GPU ' + torch.cuda.get_device_name(0) if use_cuda else 'CPU'}")
    print(f"Batch          : {batch}")

    data, config_path = prepare_ultralytics_data(DATASET_CONFIG)
    model = YOLO(MODEL_NAME)

    model.train(
        data=str(config_path)   ,
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMAGE_SIZE,
        batch=batch,
        device=device,
        workers=0,          # lebih aman untuk Windows
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name=config_path.stem + "_yolov8n",
        exist_ok=True,
        plots=True,
        save=True,
        verbose=True
    )

    print("\nTraining selesai.")
    print("Periksa folder runs/detect untuk best.pt dan hasil training.")

if __name__ == "__main__":
    main()
