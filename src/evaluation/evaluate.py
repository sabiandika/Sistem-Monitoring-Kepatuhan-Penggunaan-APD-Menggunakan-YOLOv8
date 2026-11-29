from pathlib import Path
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Sesuaikan dua baris ini dengan eksperimen yang ingin dievaluasi.
DATASET_CONFIG = "datasets/processed/construction-ppe-9class/data.yaml"
MODEL_PATH = (
    "runs/detect/construction_ppe_9class_yolov8n_e70/weights/best.pt"
)
SPLIT = "val"


def main():
    config_path = Path(DATASET_CONFIG)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config_path = config_path.resolve()

    model_path = Path(MODEL_PATH)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    model_path = model_path.resolve()

    if not config_path.is_file():
        raise FileNotFoundError(f"YAML tidak ditemukan: {config_path}")
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Bobot model belum ada: {model_path}\n"
            "Pastikan training 9 kelas sudah selesai."
        )

    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    dataset_root = Path(data.get("path", "."))
    if not dataset_root.is_absolute():
        dataset_root = (config_path.parent / dataset_root).resolve()
    data["path"] = str(dataset_root)

    # Ultralytics 8.4.x membutuhkan path YAML, bukan dictionary.
    resolved_config_path = (
        PROJECT_ROOT / "runs" / "detect" / "evaluation_9class_data.yaml"
    )
    resolved_config_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(resolved_config_path),
        split=SPLIT,
        plots=True,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="evaluation_9class",
        exist_ok=True,
    )

    print("\n===== HASIL EVALUASI =====")
    print(f"Precision : {metrics.box.mp:.4f}")
    print(f"Recall    : {metrics.box.mr:.4f}")
    print(f"mAP50     : {metrics.box.map50:.4f}")
    print(f"mAP50-95  : {metrics.box.map:.4f}")
    print(
        "\nGrafik dan confusion matrix disimpan di "
        "runs/detect/evaluation_9class/."
    )


if __name__ == "__main__":
    main()
