from pathlib import Path
import os
import sys
import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.compliance import Detection, assess_people
from src.detection.postprocess import clean_detections
DEFAULT_MODEL = ROOT / "runs/detect/construction_ppe_9class_yolov8n_e70/weights/best.pt"

st.set_page_config(page_title="Monitoring APD | YOLOv8", page_icon="🦺", layout="wide")
st.title("🦺 Sistem Monitoring Kepatuhan Penggunaan APD")
st.caption(
    "Prototipe deteksi visual berbasis YOLOv8 dengan filter anti-bocor antar kelas "
    "dan laporan persentase keyakinan (confidence %) per jenis APD."
)


def discover_available_models() -> list[str]:
    candidates = sorted(
        ROOT.glob("runs/detect/*/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    model_dir_pts = sorted(ROOT.glob("models/*.pt"))
    all_pts = [str(p.relative_to(ROOT)) for p in [*candidates, *model_dir_pts]]
    default_rel = str(DEFAULT_MODEL.relative_to(ROOT))
    if not all_pts:
        return [default_rel]
    return all_pts


@st.cache_resource
def load_model(model_path: str, mtime: int):
    return YOLO(str(model_path))


def get_model():
    uploaded = st.session_state.get("model_upload")
    if uploaded:
        tmp = ROOT / "runs" / "uploaded_model.pt"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(uploaded.getvalue())
        return load_model(str(tmp), tmp.stat().st_mtime_ns)
    path = Path(st.session_state.get("model_path", str(DEFAULT_MODEL)))
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        st.error(f"Bobot model belum ditemukan: {path}. Selesaikan training atau unggah best.pt.")
        st.stop()
    return load_model(str(path), path.stat().st_mtime_ns)


def draw_clean_boxes(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    canvas = frame.copy()
    palette = {
        "person": (255, 140, 0),
        "helmet": (40, 200, 80),
        "vest": (40, 200, 80),
        "gloves": (40, 200, 80),
        "boots": (40, 200, 80),
        "no_helmet": (30, 50, 235),
        "no_vest": (30, 50, 235),
        "no_gloves": (30, 50, 235),
        "no_boots": (30, 50, 235),
    }
    for d in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in d.xyxy)
        color = palette.get(d.cls_name.lower(), (200, 200, 0))
        label = f"{d.cls_name} {d.confidence * 100:.1f}%"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        cv2.putText(
            canvas, label, (x1 + 3, ty - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA
        )
    return canvas


def run_detection(model, frame, conf: float, imgsz: int, use_postprocess: bool = True):
    result = model.predict(
        source=frame,
        conf=conf,
        iou=0.50,
        imgsz=imgsz,
        verbose=False,
    )[0]
    names = result.names
    detections = []
    if result.boxes is not None:
        for b in result.boxes:
            cls_id = int(b.cls.item())
            name = str(names[cls_id])
            xyxy = tuple(float(x) for x in b.xyxy[0].tolist())
            detections.append(Detection(name, float(b.conf.item()), xyxy))

    if use_postprocess:
        detections = clean_detections(
            detections, resolve_conflicts=True, anatomical_check=True
        )

    annotated = draw_clean_boxes(frame, detections)
    people = assess_people(detections)
    return annotated, detections, people


def make_summary(people):
    cols = [
        "Pekerja", "Conf Person", "Status",
        "Helm", "Rompi", "Sarung tangan", "Sepatu keselamatan", "Keterangan"
    ]
    if not people:
        return pd.DataFrame(columns=cols)
    rows = []
    for p in people:
        detail = p.get("ppe_detail", p["ppe"])
        rows.append({
            "Pekerja": f"Person {p['person']}",
            "Conf Person": f"{p.get('confidence_pct', round(p['confidence'] * 100, 1)):.1f}%",
            "Status": p["status"],
            "Helm": detail.get("Helm", "-"),
            "Rompi": detail.get("Rompi", "-"),
            "Sarung tangan": detail.get("Sarung tangan", "-"),
            "Sepatu keselamatan": detail.get("Sepatu keselamatan", "-"),
            "Keterangan": p["reason"],
        })
    return pd.DataFrame(rows)


with st.sidebar:
    st.header("Pengaturan")
    available_models = discover_available_models()
    selected_model = st.selectbox("Pilih model hasil training (terbaru di atas)", options=available_models)
    st.file_uploader("Atau unggah bobot model (.pt)", type=["pt"], key="model_upload")
    model_path = st.text_input("Path model aktif", value=selected_model)
    st.session_state["model_path"] = model_path
    conf = st.slider("Confidence threshold (F1 optimal ~0.35-0.40)", 0.05, 0.95, 0.35, 0.05)
    imgsz = st.select_slider("Ukuran gambar", options=[320, 416, 512, 640, 768, 800, 960], value=640)
    use_postprocess = st.checkbox(
        "Aktifkan Filter Anti-Bocor Kelas (Conflict NMS + Anatomi)",
        value=True,
        help="Mencegah satu objek terdeteksi pakai & tidak pakai sekaligus (mis. boots + no_boots).",
    )
    st.divider()
    st.caption("Kelas model: Person, helmet, no_helmet, vest, no_vest, gloves, no_gloves, boots, no_boots.")

tab1, tab2, tab3, tab4 = st.tabs(["Dashboard", "Webcam realtime", "Upload gambar", "Upload video"])
with tab1:
    st.subheader("Ringkasan aplikasi")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah kelas", "9")
    c2.metric("Sumber input", "3")
    c3.metric("Status keluaran", "3 + Persentase (%)")
    st.markdown("""
    **Alur:** pilih sumber input → YOLOv8 mendeteksi objek → Filter Anti-Bocor menghapus tumpang tindih kelas berlawanan → APD dikaitkan ke kotak `Person` beserta nilai persentase keyakinan (%).

    **Catatan penting:** status `PATUH` hanya diberikan jika keempat kategori APD positif terdeteksi pada area pekerja. Kelas `no_*` yang terdeteksi menjadi `INDIKASI TIDAK PATUH` lengkap dengan persentasenya. Bila bukti visual belum lengkap, statusnya `TIDAK DAPAT DINILAI`.
    """)
    st.info("Aplikasi otomatis mendeteksi model terbaru di `runs/detect/*/weights/best.pt`.")

with tab3:
    st.subheader("Deteksi dari gambar")
    file = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "bmp", "webp"], key="image_file")
    if file:
        image_rgb = np.array(Image.open(file).convert("RGB"))
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        if st.button("Proses gambar", key="process_image"):
            model = get_model()
            with st.spinner("Menjalankan deteksi..."):
                annotated_bgr, dets, people = run_detection(model, image_bgr, conf, imgsz, use_postprocess)
            left, right = st.columns(2)
            left.image(image_rgb, caption="Gambar input", use_container_width=True)
            right.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), caption="Hasil deteksi YOLOv8 (%)", use_container_width=True)
            st.subheader("Status kepatuhan & persentase tiap APD")
            summary_df = make_summary(people)
            st.dataframe(summary_df, use_container_width=True)
            st.download_button(
                "Unduh rekap CSV",
                summary_df.to_csv(index=False).encode("utf-8-sig"),
                "rekap_deteksi_gambar.csv",
                "text/csv",
            )
            if not people:
                st.warning("Tidak ada objek Person yang terdeteksi.")

with tab4:
    st.subheader("Deteksi dari video")
    video = st.file_uploader("Pilih video", type=["mp4", "avi", "mov", "mkv"], key="video_file")
    if video:
        if st.button("Proses video", key="process_video"):
            model = get_model()
            suffix = Path(video.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(video.getvalue())
                in_path = tmp.name
            cap = cv2.VideoCapture(in_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out_path = str(Path(tempfile.gettempdir()) / "apd_hasil_deteksi.mp4")
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            preview = st.empty()
            progress = st.progress(0)
            status = st.empty()
            rows = []
            total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            n = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                annotated, dets, people = run_detection(model, frame, conf, imgsz, use_postprocess)
                writer.write(annotated)
                n += 1
                if n == 1 or n % 5 == 0:
                    preview.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                    status.write(f"Memproses frame {n}/{total}")
                for p in people:
                    detail = p.get("ppe_detail", {})
                    rows.append({
                        "Frame": n,
                        "Pekerja": p["person"],
                        "Status": p["status"],
                        "Helm": detail.get("Helm", "-"),
                        "Rompi": detail.get("Rompi", "-"),
                        "Sarung tangan": detail.get("Sarung tangan", "-"),
                        "Sepatu keselamatan": detail.get("Sepatu keselamatan", "-"),
                        "Keterangan": p["reason"],
                    })
                progress.progress(min(1.0, n / total))
            cap.release()
            writer.release()
            st.success(f"Video selesai diproses: {n} frame.")
            if os.path.exists(out_path):
                st.video(out_path)
                with open(out_path, "rb") as f:
                    st.download_button("Unduh video hasil deteksi", f.read(), "video_hasil_deteksi.mp4", "video/mp4")
            df = pd.DataFrame(rows)
            if not df.empty:
                st.dataframe(df, use_container_width=True)
                st.download_button("Unduh rekap CSV", df.to_csv(index=False).encode("utf-8-sig"), "rekap_deteksi_video.csv", "text/csv")
            else:
                st.warning("Tidak ada Person terdeteksi pada video.")
            try:
                os.unlink(in_path)
            except OSError:
                pass

with tab2:
    st.subheader("Webcam realtime")
    st.warning("Akses kamera realtime melalui browser memerlukan izin kamera. Untuk akses webcam lokal, jalankan Streamlit di komputer yang terhubung ke webcam.")
    try:
        from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
        import av
        import threading

        class PPEVideoProcessor(VideoProcessorBase):
            def __init__(self):
                self.model = None
                self.conf = 0.35
                self.imgsz = 640
                self.use_postprocess = True
                self.lock = threading.Lock()
                self.last_people = []

            def recv(self, frame):
                img = frame.to_ndarray(format="bgr24")
                with self.lock:
                    if self.model is None:
                        return av.VideoFrame.from_ndarray(img, format="bgr24")
                    annotated, _, people = run_detection(
                        self.model, img, self.conf, self.imgsz, self.use_postprocess
                    )
                    self.last_people = people
                return av.VideoFrame.from_ndarray(annotated, format="bgr24")

        if st.button("Muat model untuk webcam", key="load_webcam"):
            st.session_state["webcam_ready"] = True
        if st.session_state.get("webcam_ready"):
            model = get_model()
            ctx = webrtc_streamer(
                key="apd-webcam",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=PPEVideoProcessor,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )
            if ctx.video_processor:
                ctx.video_processor.model = model
                ctx.video_processor.conf = conf
                ctx.video_processor.imgsz = imgsz
                ctx.video_processor.use_postprocess = use_postprocess
                with ctx.video_processor.lock:
                    people = list(ctx.video_processor.last_people)
                st.dataframe(make_summary(people), use_container_width=True)
    except ImportError:
        st.error("Dependensi streamlit-webrtc belum terpasang. Jalankan: pip install streamlit-webrtc av")
    except Exception as exc:
        st.error(f"Webcam tidak dapat dijalankan: {exc}")

st.divider()
st.caption(
    "Catatan metodologis: pengaitan APD ke pekerja menggunakan posisi titik tengah bounding box APD di dalam kotak Person "
    "serta filter konflik kelas berlawanan (Conflict NMS) dan validasi zona anatomi."
)
