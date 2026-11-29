from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Ganti SOURCE dengan file video, gambar, folder gambar, atau "0" untuk webcam.
MODEL_PATH = (
    "runs/detect/construction_ppe_9class_yolov8n_e70/weights/best.pt"
)
SOURCE = "datasets/processed/construction-ppe-9class/images/val"
CONFIDENCE = 0.25


def main():
    model_path = (PROJECT_ROOT / MODEL_PATH).resolve()
    source = (PROJECT_ROOT / SOURCE).resolve() if SOURCE != "0" else 0

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model belum ditemukan: {model_path}\n"
            "Jalankan training 9 kelas sampai selesai terlebih dahulu."
        )
    if source != 0 and not Path(source).exists():
        raise FileNotFoundError(f"Input gambar/video tidak ditemukan: {source}")

    model = YOLO(str(model_path))
    model.predict(
        source=source,
        conf=CONFIDENCE,
        save=True,
        project=str(PROJECT_ROOT / "runs" / "predict"),
        name="ppe_detection_9class",
        exist_ok=True,
    )
    print(
        "Prediksi selesai. Periksa folder "
        "runs/predict/ppe_detection_9class."
    )


if __name__ == "__main__":
    main()
