from pathlib import Path
import os
import io, tempfile, time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO
from src.detection.compliance import Detection, assess_people

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_MODEL=ROOT/"runs/detect/construction_ppe_9class_yolov8n_e70/weights/best.pt"

st.set_page_config(page_title="Monitoring APD | YOLOv8",page_icon="🦺",layout="wide")
st.title("🦺 Sistem Monitoring Kepatuhan Penggunaan APD")
st.caption("Prototipe deteksi visual berbasis YOLOv8. Hasil merupakan indikasi untuk ditinjau petugas K3, bukan keputusan keselamatan otomatis.")

@st.cache_resource
def load_model(model_path, mtime):
    return YOLO(str(model_path))

def get_model():
    uploaded=st.session_state.get("model_upload")
    if uploaded:
        tmp=ROOT/"runs"/"uploaded_model.pt"
        tmp.parent.mkdir(parents=True,exist_ok=True)
        tmp.write_bytes(uploaded.getvalue())
        return load_model(str(tmp),tmp.stat().st_mtime_ns)
    path=Path(st.session_state.get("model_path",str(DEFAULT_MODEL)))
    if not path.is_absolute(): path=ROOT/path
    if not path.exists():
        st.error(f"Bobot model belum ditemukan: {path}. Selesaikan training atau unggah best.pt.")
        st.stop()
    return load_model(str(path),path.stat().st_mtime_ns)

def run_detection(model, frame, conf, imgsz):
    result=model.predict(source=frame,conf=conf,imgsz=imgsz,verbose=False)[0]
    names=result.names
    detections=[]
    if result.boxes is not None:
        for b in result.boxes:
            cls_id=int(b.cls.item())
            name=str(names[cls_id])
            xyxy=tuple(float(x) for x in b.xyxy[0].tolist())
            detections.append(Detection(name,float(b.conf.item()),xyxy))
    annotated=result.plot()
    people=assess_people(detections)
    return annotated,detections,people

def make_summary(people):
    if not people: return pd.DataFrame(columns=["Pekerja","Status","Keterangan"])
    return pd.DataFrame([{"Pekerja":f"Person {p['person']}","Status":p["status"],"Keterangan":p["reason"]} for p in people])

with st.sidebar:
    st.header("Pengaturan")
    st.file_uploader("Unggah bobot model (.pt)",type=["pt"],key="model_upload")
    model_path=st.text_input("Atau lokasi best.pt relatif terhadap folder proyek",value=str(DEFAULT_MODEL.relative_to(ROOT)))
    st.session_state["model_path"]=model_path
    conf=st.slider("Confidence threshold",0.05,0.95,0.25,0.05)
    imgsz=st.select_slider("Ukuran gambar",options=[320,416,512,640,768,960],value=640)
    st.divider()
    st.caption("Kelas model: Person, helmet, no_helmet, vest, no_vest, gloves, no_gloves, boots, no_boots.")

tab1,tab2,tab3,tab4=st.tabs(["Dashboard","Webcam realtime","Upload gambar","Upload video"])
with tab1:
    st.subheader("Ringkasan aplikasi")
    c1,c2,c3=st.columns(3)
    c1.metric("Jumlah kelas", "9")
    c2.metric("Sumber input","3")
    c3.metric("Status keluaran","3")
    st.markdown("""
    **Alur:** pilih sumber input → YOLOv8 mendeteksi objek → hasil APD dikaitkan secara geometris dengan kotak Person → sistem menampilkan status visual.

    **Catatan penting:** status PATUH hanya diberikan jika keempat kategori APD positif terdeteksi pada area pekerja. Ketiadaan deteksi APD positif saja tidak dianggap pelanggaran. Kelas `no_*` yang terdeteksi menjadi indikasi tidak patuh. Bila bukti tidak lengkap, statusnya TIDAK DAPAT DINILAI.
    """)
    st.info("Aplikasi ini tidak membutuhkan akun pengguna maupun database. Rekap dapat diunduh dari tab pemrosesan.")

with tab3:
    st.subheader("Deteksi dari gambar")
    file=st.file_uploader("Pilih gambar",type=["jpg","jpeg","png","bmp","webp"],key="image_file")
    if file:
        image=np.array(Image.open(file).convert("RGB"))
        if st.button("Proses gambar",key="process_image"):
            model=get_model()
            with st.spinner("Menjalankan deteksi..."):
                annotated,dets,people=run_detection(model,image,conf,imgsz)
            left,right=st.columns(2)
            left.image(image,caption="Gambar input",use_container_width=True)
            right.image(cv2.cvtColor(annotated,cv2.COLOR_BGR2RGB),caption="Hasil deteksi YOLOv8",use_container_width=True)
            st.subheader("Status kepatuhan visual")
            st.dataframe(make_summary(people),use_container_width=True)
            st.download_button("Unduh rekap CSV",make_summary(people).to_csv(index=False).encode("utf-8-sig"),"rekap_deteksi_gambar.csv","text/csv")
            if not people: st.warning("Tidak ada objek Person yang terdeteksi.")

with tab4:
    st.subheader("Deteksi dari video")
    video=st.file_uploader("Pilih video",type=["mp4","avi","mov","mkv"],key="video_file")
    if video:
        if st.button("Proses video",key="process_video"):
            model=get_model()
            suffix=Path(video.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as tmp: tmp.write(video.getvalue()); in_path=tmp.name
            cap=cv2.VideoCapture(in_path)
            fps=cap.get(cv2.CAP_PROP_FPS) or 25.0
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out_path=str(Path(tempfile.gettempdir())/"apd_hasil_deteksi.mp4")
            writer=cv2.VideoWriter(out_path,cv2.VideoWriter_fourcc(*"mp4v"),fps,(width,height))
            preview=st.empty(); progress=st.progress(0); status=st.empty()
            rows=[]; total=max(1,int(cap.get(cv2.CAP_PROP_FRAME_COUNT))); n=0
            while True:
                ok,frame=cap.read()
                if not ok: break
                annotated,dets,people=run_detection(model,frame,conf,imgsz)
                writer.write(annotated); n+=1
                if n==1 or n%5==0:
                    preview.image(cv2.cvtColor(annotated,cv2.COLOR_BGR2RGB),channels="RGB",use_container_width=True)
                    status.write(f"Memproses frame {n}/{total}")
                for p in people:
                    rows.append({"Frame":n,"Pekerja":p["person"],"Status":p["status"],"Keterangan":p["reason"]})
                progress.progress(min(1.0,n/total))
            cap.release(); writer.release()
            st.success(f"Video selesai diproses: {n} frame.")
            if os.path.exists(out_path):
                st.video(out_path)
                with open(out_path,"rb") as f: st.download_button("Unduh video hasil deteksi",f.read(),"video_hasil_deteksi.mp4","video/mp4")
            df=pd.DataFrame(rows)
            if not df.empty:
                st.dataframe(df,use_container_width=True)
                st.download_button("Unduh rekap CSV",df.to_csv(index=False).encode("utf-8-sig"),"rekap_deteksi_video.csv","text/csv")
            else: st.warning("Tidak ada Person terdeteksi pada video.")
            try: os.unlink(in_path)
            except OSError: pass

with tab2:
    st.subheader("Webcam realtime")
    st.warning("Akses kamera realtime melalui browser memerlukan izin kamera. Untuk akses webcam lokal, jalankan Streamlit di komputer yang terhubung ke webcam.")
    try:
        from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
        import av, threading
        class PPEVideoProcessor(VideoProcessorBase):
            def __init__(self):
                self.model=None
                self.conf=0.25
                self.imgsz=640
                self.lock=threading.Lock()
                self.last_people=[]
            def recv(self,frame):
                img=frame.to_ndarray(format="bgr24")
                with self.lock:
                    if self.model is None:
                        return av.VideoFrame.from_ndarray(img,format="bgr24")
                    annotated,_,people=run_detection(self.model,img,self.conf,self.imgsz)
                    self.last_people=people
                return av.VideoFrame.from_ndarray(annotated,format="bgr24")
        if st.button("Muat model untuk webcam",key="load_webcam"):
            st.session_state["webcam_ready"]=True
        if st.session_state.get("webcam_ready"):
            model=get_model()
            ctx=webrtc_streamer(
                key="apd-webcam",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=PPEVideoProcessor,
                media_stream_constraints={"video":True,"audio":False},
                async_processing=True,
            )
            if ctx.video_processor:
                ctx.video_processor.model=model
                ctx.video_processor.conf=conf
                ctx.video_processor.imgsz=imgsz
                with ctx.video_processor.lock:
                    people=list(ctx.video_processor.last_people)
                st.dataframe(make_summary(people),use_container_width=True)
    except ImportError:
        st.error("Dependensi streamlit-webrtc belum terpasang. Jalankan: pip install streamlit-webrtc av")
    except Exception as exc:
        st.error(f"Webcam tidak dapat dijalankan: {exc}")

st.divider()
st.caption("Catatan metodologis: pengaitan APD ke pekerja menggunakan posisi titik tengah bounding box APD yang berada di dalam bounding box Person. Pendekatan ini merupakan aturan geometris sederhana dan perlu diuji/ditingkatkan; bukan bukti identitas atau kepastian pemakaian APD.")
