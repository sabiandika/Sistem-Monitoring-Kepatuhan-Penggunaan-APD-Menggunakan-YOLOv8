PPE-Monitoring-System/
│
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── README.md
│
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_data_preprocessing.ipynb
│   └── 04_model_evaluation.ipynb
│
├── src/
│   ├── data/
│   │   ├── inspect_dataset.py
│   │   └── validate_labels.py
│   │
│   ├── training/
│   │   └── train.py
│   │
│   ├── evaluation/
│   │   └── evaluate.py
│   │
│   ├── detection/
│   │   ├── detector.py
│   │   └── compliance.py
│   │
│   └── utils/
│
├── models/
│   ├── checkpoints/
│   └── best/
│
├── experiments/
│   ├── yolov8n/
│   └── yolov8s/
│
├── app/
│   ├── main.py
│   └── dashboard.py
│
├── tests/
│
├── requirements.txt
├── README.md
└── .gitignore