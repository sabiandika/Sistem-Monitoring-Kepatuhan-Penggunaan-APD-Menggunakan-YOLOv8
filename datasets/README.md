# Dataset APD

ZIP project ini tidak menyertakan gambar dan anotasi dataset.

Letakkan dataset berformat YOLO pada:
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

Setiap gambar harus memiliki file `.txt` anotasi dengan nama yang sama
(misal `img001.jpg` dan `img001.txt`), kecuali gambar memang tidak memiliki objek.
Pastikan ID kelas pada label sesuai dengan urutan `names` di
`configs/datasets/construction_ppe.yaml`.
