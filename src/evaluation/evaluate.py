from pathlib import Path
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_CONFIG = "datasets/processed/construction-ppe-9class/data.yaml"
MODEL_PATH = "runs/detect/construction_ppe_9class_yolov8n_e70/weights/best.pt"
SPLIT = "val"


def resolve_path(value):
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def main():
    config_path = resolve_path(DATASET_CONFIG)
    model_path = resolve_path(MODEL_PATH)

    if not config_path.is_file():
        raise FileNotFoundError(f"YAML dataset tidak ditemukan: {config_path}")
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Bobot model tidak ditemukan: {model_path}\n"
            "Selesaikan training terlebih dahulu."
        )

    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    dataset_root = Path(data.get("path", "."))
    if not dataset_root.is_absolute():
        dataset_root = (config_path.parent / dataset_root).resolve()
    data["path"] = str(dataset_root)

    resolved_yaml = PROJECT_ROOT / "runs" / "detect" / "evaluation_9class_data.yaml"
    resolved_yaml.parent.mkdir(parents=True, exist_ok=True)
    with resolved_yaml.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(resolved_yaml),
        split=SPLIT,
        plots=True,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="evaluation_9class",
        exist_ok=False,
    )

    print("\n========== HASIL EVALUASI ==========")
    print(f"Model     : {model_path}")
    print(f"Dataset   : {config_path}")
    print(f"Split     : {SPLIT}")
    print(f"Precision : {metrics.box.mp:.4f}")
    print(f"Recall    : {metrics.box.mr:.4f}")
    print(f"mAP50     : {metrics.box.map50:.4f}")
    print(f"mAP50-95  : {metrics.box.map:.4f}")

    print("\nPer-class mAP50:")
    for class_id, map50 in zip(metrics.box.ap_class_index, metrics.box.ap50):
        print(f"{int(class_id):2} | {model.names[int(class_id)]:<12} | {float(map50):.4f}")

    print("\nGrafik dan confusion matrix tersimpan pada folder hasil evaluasi.")


if __name__ == "__main__":
    main()
