
from pathlib import Path
from collections import Counter
import yaml

# Lokasi dataset
DATASET_DIR = Path(
    r"C:\Users\sabia\Documents\.tugas kuliah\individu\project\apd\datasets\raw\construction-ppe"
)

# Cari konfigurasi YAML
yaml_files = list(DATASET_DIR.glob("*.yaml"))

if not yaml_files:
    yaml_files = list(DATASET_DIR.glob("*.yaml"))

if not yaml_files:
    raise FileNotFoundError("File YAML dataset tidak ditemukan!")

with open(yaml_files[0], "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

names = config["names"]

if isinstance(names, list):
    class_names = {
        i: name for i, name in enumerate(names)
    }
else:
    class_names = {
        int(k): v for k, v in names.items()
    }

print("=" * 45)
print("DATASET INFORMATION")
print("=" * 45)

print("Dataset:", DATASET_DIR.name)
print("Jumlah kelas:", len(class_names))

for class_id, name in class_names.items():
    print(f"{class_id}: {name}")

# Periksa gambar dan anotasi
for split in ["train", "val"]:

    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    images = [
        p for p in image_dir.glob("*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    labels = list(label_dir.glob("*.txt"))

    class_counter = Counter()
    invalid_labels = 0

    for label_file in labels:

        with open(label_file, "r") as file:
            for line in file:

                values = line.strip().split()

                if len(values) != 5:
                    invalid_labels += 1
                    continue

                try:
                    class_id = int(values[0])
                    class_counter[class_id] += 1
                except ValueError:
                    invalid_labels += 1

    print("\n" + "=" * 45)
    print(f"DATA SPLIT: {split.upper()}")
    print("=" * 45)

    print("Jumlah gambar:", len(images))
    print("Jumlah file label:", len(labels))
    print("Label tidak valid:", invalid_labels)

    print("\nDistribusi objek:")

    for class_id, count in sorted(class_counter.items()):
        name = class_names.get(class_id, "Unknown")
        print(f"{name}: {count}")
