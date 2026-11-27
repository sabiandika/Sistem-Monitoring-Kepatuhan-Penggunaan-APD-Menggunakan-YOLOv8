
from pathlib import Path
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Sesuaikan dua baris ini dengan eksperimen yang ingin dievaluasi.
DATASET_CONFIG = "configs/datasets/construction_ppe.yaml"
MODEL_PATH = "runs/detect/construction_ppe_yolov8n/weights/best.pt"
SPLIT = "val"

def main():
    config_path = (PROJECT_ROOT / DATASET_CONFIG).resolve()
    model_path = (PROJECT_ROOT / MODEL_PATH).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"YAML tidak ditemukan: {config_path}")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Bobot model belum ada: {model_path}\n"
            "Training belum berhasil atau MODEL_PATH belum disesuaikan."
        )

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    root = Path(data.get("path", "."))
    if not root.is_absolute():
        root = (config_path.parent / root).resolve()
    data["path"] = str(root)

    model = YOLO(str(model_path))
    metrics = model.val(data=data, split=SPLIT, plots=True)

    print("\n===== HASIL EVALUASI =====")
    print(f"Precision : {metrics.box.mp:.4f}")
    print(f"Recall    : {metrics.box.mr:.4f}")
    print(f"mAP50     : {metrics.box.map50:.4f}")
    print(f"mAP50-95  : {metrics.box.map:.4f}")
    print("\nGrafik dan confusion matrix disimpan di folder runs/detect/val*.")

if __name__ == "__main__":
    main()
