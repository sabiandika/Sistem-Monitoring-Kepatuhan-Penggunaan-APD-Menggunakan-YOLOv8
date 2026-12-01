# Aplikasi Streamlit Monitoring APD

## Prasyarat
- Python 3.10-3.12 disarankan.
- Bobot model YOLOv8 hasil training (`best.pt`) untuk eksperimen 9 kelas.
- Dataset dan model tetap berada pada struktur proyek ini.

## Instalasi
Aktifkan virtual environment proyek, lalu:
```powershell
python -m pip install -r requirements.txt
```
Pasang PyTorch sesuai dukungan CUDA perangkat melalui petunjuk resmi PyTorch terlebih dahulu bila ingin GPU. Jangan menginstal ulang PyTorch di setiap kali menjalankan aplikasi.

## Menjalankan
Dari root folder proyek:
```powershell
python -m streamlit run app/main.py
```
Buka alamat lokal yang ditampilkan Streamlit. Untuk webcam realtime, izinkan akses kamera pada browser. Akses dari perangkat lain melalui jaringan memerlukan konfigurasi jaringan dan HTTPS yang sesuai; webcam perangkat pengguna tidak otomatis menjadi webcam server.

## Bobot model
Secara default aplikasi mencari:
`runs/detect/construction_ppe_9class_yolov8n_e70/weights/best.pt`

Jika nama folder eksperimen berbeda, ubah path pada sidebar atau unggah `best.pt`.

## Fitur
1. Webcam realtime melalui `streamlit-webrtc`.
2. Upload gambar.
3. Upload video dan ekspor video hasil anotasi.
4. Rekap status pekerja dalam CSV.

## Logika status
- PATUH: empat kelas positif `helmet`, `vest`, `gloves`, `boots` terdeteksi pada area bounding box Person dan tidak ditemukan kelas `no_*`.
- INDIKASI TIDAK PATUH: satu atau lebih kelas `no_helmet`, `no_vest`, `no_gloves`, `no_boots` terdeteksi dan terasosiasi dengan Person.
- TIDAK DAPAT DINILAI: bukti visual belum cukup untuk seluruh kategori APD dan tidak ada kelas `no_*` yang terdeteksi.

Pengaitan objek menggunakan titik tengah bounding box APD yang berada di dalam bounding box Person. Ini heuristik geometris sederhana, bukan object tracking dan bukan jaminan bahwa APD benar-benar dipakai. Uji hasilnya terhadap anotasi ground truth dan lakukan peninjauan manual. Khusus kelas gloves/boots yang dapat berada di tepi atau di luar kotak Person, aturan asosiasi perlu diuji dengan contoh dataset.

## Batasan
- Tidak ada login, manajemen akun, MySQL, ERD/LRS, atau penyimpanan riwayat permanen.
- Webcam realtime membutuhkan browser yang mendukung WebRTC. Saat aplikasi di-host, browser biasanya membutuhkan HTTPS dan konfigurasi ICE/STUN/TURN.
- File sementara dan hasil unduhan tidak dimaksudkan sebagai arsip monitoring permanen.
- Status merupakan indikasi visual, bukan pengganti keputusan petugas K3.
