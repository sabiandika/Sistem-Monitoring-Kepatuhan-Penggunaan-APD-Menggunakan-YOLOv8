# Pipeline YOLOv8 Monitoring APD - 9 Kelas

## Ruang lingkup eksperimen

Kelas final:
`Person`, `helmet`, `no_helmet`, `vest`, `no_vest`, `gloves`, `no_gloves`, `boots`, `no_boots`.

Kelas `goggles`, `no_goggle`, dan `forklift` dikeluarkan dari eksperimen ini. Dataset sumber 12 kelas tetap disimpan di `datasets/raw/` dan tidak diubah.

**Catatan metodologis:** deteksi `Person` dan deteksi APD sebagai objek terpisah belum membuktikan APD tersebut dipakai oleh orang tertentu. Pengaitan APD ke pekerja membutuhkan tahap lanjutan seperti analisis posisi bounding box dan/atau tracking.

## Struktur folder

Struktur proyek yang sudah ada dipertahankan. Dataset hasil preprocessing dibuat di:

```text
datasets/processed/construction-ppe-9class/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── data.yaml
```

## Urutan menjalankan

Jalankan perintah dari root folder proyek dan pastikan terminal menggunakan `.venv`.

1. Periksa dataset sumber dan jalankan `notebooks/01_eda.ipynb` dengan kernel `.venv`.
2. Buat dataset 9 kelas:

   ```powershell
   python src/data/prepare_dataset.py --config configs/datasets/construction_ppe.yaml
   ```

   Jika folder hasil sudah ada dan berisi `data.yaml`, script akan melewatinya tanpa menghapus atau menyalin ulang data. Ini disengaja agar dataset yang sudah valid tidak terhapus secara tidak sengaja.
3. Periksa dataset hasil:

   ```powershell
   python src/data/inspect_dataset.py --config datasets/processed/construction-ppe-9class/data.yaml
   ```

   Pastikan jumlah gambar dan label cocok, `Missing label files: 0`, `Extra label files: 0`, dan `Invalid rows: 0`. Periksa gambar yang memiliki label kosong. Label kosong dapat benar jika gambar memang tidak memiliki objek dari 9 kelas target, tetapi jangan menganggapnya benar sebelum dicek.
4. Jalankan training:

   ```powershell
   python src/training/train.py
   ```

   Konfigurasi awal eksperimen: YOLOv8n pretrained, maksimum 70 epoch, patience 15, image size 640, batch GPU 16, seed 42, dan early stopping. Training dapat berhenti sebelum 70 epoch jika validasi tidak membaik selama patience yang ditentukan.
5. Evaluasi model terbaik:

   ```powershell
   python src/evaluation/evaluate.py
   ```
6. Uji prediksi:

   ```powershell
   python src/detection/predict.py
   ```

## Lokasi hasil

- Baseline 12 kelas yang sudah ada: `runs/detect/construction_ppe_yolov8n/`
- Eksperimen 9 kelas: `runs/detect/construction_ppe_9class_yolov8n_e70/`
- Hasil prediksi: `runs/predict/ppe_detection_9class/`

Training disetel agar tidak menimpa folder eksperimen dengan nama yang sama. Jika eksperimen dijalankan ulang, Ultralytics akan membuat nama run berikutnya (misalnya dengan akhiran angka).

## Catatan evaluasi

- `Precision`, `Recall`, `mAP50`, dan `mAP50-95` perlu dilaporkan bersama, bukan hanya satu angka akurasi.
- Periksa confusion matrix, kurva PR, dan hasil prediksi visual untuk melihat kelas yang sering tertukar.
- Maksimum 70 epoch bukan jaminan hasil lebih baik daripada eksperimen 100 epoch sebelumnya.
- Model 12 kelas dan 9 kelas memiliki ruang lingkup berbeda, sehingga metrik keduanya bukan perbandingan apple-to-apple.
- Jangan menyimpulkan sistem sudah dapat menilai kepatuhan per pekerja hanya dari deteksi objek APD.
