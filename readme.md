# Sistem Monitoring Kepatuhan Penggunaan APD Menggunakan YOLOv8

## Menyiapkan environment (Windows PowerShell)

Aktifkan virtual environment project terlebih dahulu. Pastikan PyTorch yang
terpasang sesuai dengan CUDA/GPU laptop. Jangan memasang ulang PyTorch secara
acak dari requirements karena build CPU/CUDA harus disesuaikan dengan perangkat.

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m pip install -r requirements.txt
```

## Struktur dataset

Letakkan dataset YOLO di `datasets/raw/construction-ppe/` dengan susunan:

```text
construction-ppe/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

Sesuaikan nama kelas pada `configs/datasets/construction_ppe.yaml` jika dataset
yang digunakan memiliki kelas atau urutan ID berbeda.

## Jalankan training

Jalankan dari root folder project:

```powershell
python src/training/train.py
```

Script juga membangun root project dari lokasi file, sehingga tidak bergantung
pada current working directory. Hasil training disimpan di:

`runs/detect/construction_ppe_yolov8n/`

Bobot terbaik berada di `weights/best.pt`.

## Catatan

Training pertama mengunduh bobot awal `yolov8n.pt` jika belum tersedia.
Untuk baseline, gunakan konfigurasi awal terlebih dahulu. Jangan melakukan
tuning sebelum baseline berhasil dan metrik validasi tersimpan.
