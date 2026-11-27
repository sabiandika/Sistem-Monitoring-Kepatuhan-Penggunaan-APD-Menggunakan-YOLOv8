
from pathlib import Path
from collections import Counter
import argparse
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def load_dataset_config(config_file):
    config_path = Path(config_file).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"YAML tidak ditemukan: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    root = Path(config.get("path", "."))
    if not root.is_absolute():
        root = (config_path.parent / root).resolve()

    names = config["names"]
    if isinstance(names, list):
        names = {i: name for i, name in enumerate(names)}
    else:
        names = {int(k): v for k, v in names.items()}

    return config, root, names

def label_dir_from_image_dir(image_dir):
    parts = list(image_dir.parts)
    if "images" not in parts:
        return None
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config, root, names = load_dataset_config(args.config)
    print(f"\nDataset root: {root}")
    print(f"Config: {Path(args.config).resolve()}")
    print(f"Classes ({len(names)}): {names}")

    total_images, total_label_files = 0, 0
    counts = Counter()
    invalid = []

    for split in ("train", "val", "test"):
        if not config.get(split):
            continue

        image_dir = Path(config[split])
        if not image_dir.is_absolute():
            image_dir = (root / image_dir).resolve()

        print(f"\n--- {split.upper()} ---")
        print(f"Image directory: {image_dir}")
        if not image_dir.exists():
            print("FOLDER GAMBAR TIDAK DITEMUKAN")
            continue

        images = [p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        total_images += len(images)
        label_dir = label_dir_from_image_dir(image_dir)
        print(f"Images: {len(images)}")

        if label_dir is None or not label_dir.exists():
            print(f"Label directory tidak ditemukan: {label_dir}")
            continue

        labels = list(label_dir.rglob("*.txt"))
        total_label_files += len(labels)
        print(f"Label files: {len(labels)}")

        for label_file in labels:
            with label_file.open("r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    values = line.split()
                    if not values:
                        continue
                    try:
                        if len(values) != 5:
                            raise ValueError("format bukan 5 kolom")
                        class_id = int(float(values[0]))
                        coords = [float(x) for x in values[1:]]
                        if class_id not in names:
                            raise ValueError(f"class id {class_id} tidak ada di names")
                        if not all(0 <= x <= 1 for x in coords):
                            raise ValueError("koordinat di luar 0..1")
                        counts[class_id] += 1
                    except ValueError as e:
                        invalid.append(f"{label_file}:{line_no}: {e}")

    print("\n--- RINGKASAN ---")
    print(f"Total images: {total_images}")
    print(f"Total label files: {total_label_files}")
    print(f"Total annotated objects: {sum(counts.values())}")
    print(f"Invalid rows: {len(invalid)}")
    for class_id, name in names.items():
        print(f"{class_id:>2} | {name:<16} | {counts[class_id]}")
    for item in invalid[:20]:
        print("INVALID:", item)

if __name__ == "__main__":
    main()
