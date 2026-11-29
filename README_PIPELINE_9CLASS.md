# Pipeline YOLOv8 Monitoring APD - 9 Kelas

## Tujuan
Membuat dataset eksperimen 9 kelas dari dataset sumber 12 kelas tanpa mengubah folder raw.

## Kelas target
0 Person, 1 helmet, 2 no_helmet, 3 vest, 4 no_vest, 5 gloves, 6 no_gloves, 7 boots, 8 no_boots.

Kelas goggles, no_goggle, dan forklift dikeluarkan dari anotasi. Gambar sumber tetap disalin; gambar yang setelah filter tidak memiliki anotasi target akan memiliki file label kosong. Periksa jumlah label kosong sebelum training dan pastikan gambar tersebut memang tidak mengandung objek target yang terlewat anotasinya.

## Urutan menjalankan
1. Pastikan dataset asli berada di `datasets/raw/construction-ppe/` dengan pasangan `images/train`, `images/val`, `labels/train`, `labels/val`.
2. Jalankan EDA: buka `notebooks/01_eda.ipynb`, pilih kernel `.venv`, lalu Run All. Notebook default membaca YAML sumber 12 kelas.
3. Buat dataset 9 kelas dari root project: `python src/data/prepare_dataset.py --config configs/datasets/construction_ppe.yaml`.
4. Periksa hasil: `python src/data/inspect_dataset.py --config datasets/processed/construction-ppe-9class/data.yaml`.
5. Jika jumlah gambar, kelas, label kosong, dan invalid rows masuk akal, jalankan training: `python src/training/train.py`. Default maksimum 70 epoch, patience 15.
6. Evaluasi: `python src/evaluation/evaluate.py`.

## Catatan penting
- Jangan menghapus atau mengedit dataset `raw`.
- Script preprocessing tidak menimpa output yang sudah ada. Jika output sudah ada, pilih folder output baru atau pindahkan folder hasil lama terlebih dahulu.
- Training 9 kelas disimpan di `runs/detect/construction_ppe_9class_yolov8n_e70/`.
- Baseline 12 kelas `runs/detect/construction_ppe_yolov8n/` jangan dihapus.
- Model 12 kelas dan 9 kelas memiliki ruang lingkup berbeda; jangan menyajikan perbandingan metrik keduanya sebagai eksperimen apple-to-apple.
- `best.pt` adalah checkpoint terbaik menurut validasi selama training, bukan bukti bahwa dataset atau sistem sudah benar.
