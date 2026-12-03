from pathlib import Path
import argparse
import sys
import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.compliance import Detection, assess_people
from src.detection.postprocess import clean_detections

DEFAULT_MODEL = "runs/detect/construction_ppe_9class_yolov8s_improved/weights/best.pt"
FALLBACK_MODEL = "runs/detect/construction_ppe_9class_yolov8n_e70/weights/best.pt"
DEFAULT_SOURCE = "datasets/processed/construction-ppe-9class/images/val"


def resolve_default_model() -> Path:
    preferred = (PROJECT_ROOT / DEFAULT_MODEL).resolve()
    if preferred.is_file():
        return preferred
    return (PROJECT_ROOT / FALLBACK_MODEL).resolve()


def draw_predictions(frame, detections: list[Detection]):
    canvas = frame.copy()
    for d in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in d.xyxy)
        is_neg = d.cls_name.lower().startswith("no_")
        color = (30, 50, 235) if is_neg else ((255, 140, 0) if d.cls_name.lower() == "person" else (40, 200, 80))
        label = f"{d.cls_name} {d.confidence * 100:.1f}%"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas, label, (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA
        )
    return canvas


def main():
    parser = argparse.ArgumentParser(
        description="Prediksi APD 9 kelas dengan Filter Anti-Bocor & laporan persentase confidence."
    )
    parser.add_argument("--model", default=None, help="Path ke weights best.pt.")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Path gambar/folder/video.")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (default 0.35).")
    parser.add_argument("--imgsz", type=int, default=800, help="Ukuran resolusi inferensi.")
    parser.add_argument("--name", default="ppe_detection_9class_clean", help="Nama folder di runs/predict/.")
    parser.add_argument("--no-clean", action="store_true", help="Matikan filter anti-bocor antar kelas.")
    args = parser.parse_args()

    model_path = (PROJECT_ROOT / args.model).resolve() if args.model else resolve_default_model()
    source_path = (PROJECT_ROOT / args.source).resolve()

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model belum ditemukan: {model_path}\n"
            "Jalankan training terlebih dahulu atau arahkan --model ke file best.pt."
        )
    if not source_path.exists():
        raise FileNotFoundError(f"Input gambar/video tidak ditemukan: {source_path}")

    out_dir = PROJECT_ROOT / "runs" / "predict" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model aktif  : {model_path}")
    print(f"Sumber input : {source_path}")
    print(f"Output       : {out_dir}")

    model = YOLO(str(model_path))
    results = model.predict(
        source=str(source_path),
        conf=args.conf,
        iou=0.50,
        imgsz=args.imgsz,
        stream=True,
        verbose=False,
    )

    count = 0
    for r in results:
        names = r.names
        dets = []
        if r.boxes is not None:
            for b in r.boxes:
                cls_id = int(b.cls.item())
                xyxy = tuple(float(x) for x in b.xyxy[0].tolist())
                dets.append(Detection(str(names[cls_id]), float(b.conf.item()), xyxy))

        if not args.no_clean:
            dets = clean_detections(dets, resolve_conflicts=True, anatomical_check=True)

        people = assess_people(dets)
        annotated = draw_predictions(r.orig_img, dets)
        img_name = Path(r.path).name
        cv2.imwrite(str(out_dir / img_name), annotated)
        count += 1

        if count <= 5 and people:
            print(f"\n[{img_name}]")
            for p in people:
                print(f"  Person {p['person']} ({p['confidence_pct']}%): {p['status']} -> {p['ppe_detail']}")

    print(f"\nPrediksi selesai ({count} file). Periksa folder: {out_dir}")


if __name__ == "__main__":
    main()
