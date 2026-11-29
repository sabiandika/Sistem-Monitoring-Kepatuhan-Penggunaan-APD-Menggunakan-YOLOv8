# Sistem Monitoring Kepatuhan Penggunaan APD Menggunakan YOLOv8

Project ini mempertahankan struktur folder yang sudah digunakan:
`configs/`, `datasets/`, `notebooks/`, dan `src/`. Proses preprocessing menambahkan
satu script di dalam `src/data/`, tanpa membuat struktur project baru.

## 1. Environment

Aktifkan virtual environment project. Pastikan PyTorch yang terpasang sesuai
CUDA/GPU laptop. Jangan memasang ulang PyTorch secara acak dari requirements.

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m pip install -r requirements.txt
```

## 2. Dataset sumber (12 kelas)

Letakkan dataset asli di:

`datasets/raw/construction-ppe/`

Struktur minimum:

```text
construction-ppe/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

Konfigurasi sumber berada di `configs/datasets/construction_ppe.yaml`.
Dataset sumber tidak dimodifikasi oleh script preprocessing.

## 3. EDA dataset sumber

Buka `notebooks/01_eda.ipynb`, pilih kernel `.venv`, lalu jalankan seluruh cell.
Notebook ini mendokumentasikan distribusi kelas, jumlah gambar per split,
pemeriksaan anotasi dasar, dan contoh bounding box pada dataset sumber 12 kelas.

## 4. Membuat dataset 9 kelas

Ruang lingkup model yang disepakati:

| ID baru | Kelas |
|---:|---|
| 0 | Person |
| 1 | helmet |
| 2 | no_helmet |
| 3 | vest |
| 4 | no_vest |
| 5 | gloves |
| 6 | no_gloves |
| 7 | boots |
| 8 | no_boots |

Kelas `goggles`, `no_goggle`, dan `forklift` tidak digunakan pada model 9 kelas.

Jalankan dari root project:

```powershell
python src/data/prepare_dataset.py --config configs/datasets/construction_ppe.yaml
```

Output dibuat di:

`datasets/processed/construction-ppe-9class/`

Script menyalin gambar, memfilter anotasi, mengubah ID kelas, dan membuat
`data.yaml`. Folder `datasets/raw/` tidak diubah. Gambar yang setelah filter
tidak memiliki anotasi kelas target tetap disalin dengan label kosong; jumlahnya
ditampilkan di akhir preprocessing dan harus diperiksa sebelum training.

Jika folder output sudah ada, script tidak akan menimpanya. Untuk membuat ulang
secara sengaja:

```powershell
python src/data/prepare_dataset.py --config configs/datasets/construction_ppe.yaml --overwrite
```

## 5. Periksa dataset hasil preprocessing

```powershell
python src/data/inspect_dataset.py --config datasets/processed/construction-ppe-9class/data.yaml
```

Pastikan:
- Classes berjumlah 9 dan urutannya sesuai tabel.
- Invalid rows = 0.
- Missing label files = 0.
- Periksa jumlah empty label files.
- Periksa distribusi objek per kelas.

Jangan lanjut training jika ditemukan anotasi invalid atau jumlah gambar tanpa
objek target belum ditinjau.

## 6. Training model 9 kelas

Parameter default di bagian atas `src/training/train.py`:

- `EPOCHS = 70`
- `PATIENCE = 15`
- `IMAGE_SIZE = 640`
- `BATCH_GPU = 16`
- `BATCH_CPU = 4`

Jalankan:

```powershell
python src/training/train.py
```

Hasil disimpan terpisah di:

`runs/detect/construction_ppe_9class_yolov8n_e70/`

Baseline lama 12 kelas di `runs/detect/construction_ppe_yolov8n/` jangan dihapus.
Kedua eksperimen memiliki ruang lingkup kelas berbeda, jadi metriknya bukan
perbandingan langsung yang setara.

## 7. Evaluasi dan prediksi

Setelah training 9 kelas selesai:

```powershell
python src/evaluation/evaluate.py
python src/detection/predict.py
```

Path model dan dataset dapat diubah pada bagian konfigurasi di awal masing-masing
script. Evaluasi menggunakan file YAML, bukan dictionary Python, agar kompatibel
dengan versi Ultralytics yang digunakan project.

## Catatan

ZIP project tidak menyertakan file gambar dan anotasi dataset. Pastikan dataset
lokal tersedia pada lokasi yang ditentukan di YAML.
