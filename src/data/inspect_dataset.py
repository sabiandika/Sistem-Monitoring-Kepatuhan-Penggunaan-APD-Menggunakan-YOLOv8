from pathlib import Path
from collections import Counter
import argparse
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_dataset_config(config_file):
    config_path = Path(config_file).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"YAML tidak ditemukan: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    root = Path(config.get("path", "."))
    if not root.is_absolute():
        root = (config_path.parent / root).resolve()

    raw_names = config["names"]
    if isinstance(raw_names, list):
        names = {i: name for i, name in enumerate(raw_names)}
    else:
        names = {int(class_id): name for class_id, name in raw_names.items()}

    return config, root, names


def label_dir_from_image_dir(image_dir):
    parts = list(image_dir.parts)
    if "images" not in parts:
        return None
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config, root, names = load_dataset_config(args.config)
    print(f"\nDataset root: {root}")
    print(f"Config: {Path(args.config).resolve()}")
    print(f"Classes ({len(names)}): {names}")

    total_images = 0
    total_label_files = 0
    total_empty_labels = 0
    counts = Counter()
    invalid = []
    missing_labels = []
    extra_labels = []

    for split in ("train", "val", "test"):
        if not config.get(split):
            continue

        image_dir = Path(config[split])
        if not image_dir.is_absolute():
            image_dir = (root / image_dir).resolve()

        label_dir = label_dir_from_image_dir(image_dir)

        print(f"\n--- {split.upper()} ---")
        print(f"Image directory: {image_dir}")
        if not image_dir.is_dir():
            print("FOLDER GAMBAR TIDAK DITEMUKAN")
            continue

        images = sorted(
            path for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        total_images += len(images)
        print(f"Images: {len(images)}")

        if label_dir is None or not label_dir.is_dir():
            print(f"Label directory tidak ditemukan: {label_dir}")
            continue

        image_relatives = {path.relative_to(image_dir).with_suffix(".txt") for path in images}
        label_relatives = {
            path.relative_to(label_dir)
            for path in label_dir.rglob("*.txt")
        }
        missing = sorted(image_relatives - label_relatives)
        extra = sorted(label_relatives - image_relatives)
        missing_labels.extend(f"{split}/{path}" for path in missing)
        extra_labels.extend(f"{split}/{path}" for path in extra)

        labels = sorted(path for path in label_dir.rglob("*.txt") if path.is_file())
        total_label_files += len(labels)
        print(f"Label files: {len(labels)}")
        print(f"Missing label files: {len(missing)}")
        print(f"Extra label files: {len(extra)}")

        for label_file in labels:
            lines = [
                line.strip()
                for line in label_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if not lines:
                total_empty_labels += 1

            for line_no, line in enumerate(lines, 1):
                values = line.split()
                try:
                    if len(values) != 5:
                        raise ValueError("format bukan 5 kolom")
                    class_value = float(values[0])
                    class_id = int(class_value)
                    if class_value != class_id:
                        raise ValueError("class ID bukan bilangan bulat")
                    coords = [float(value) for value in values[1:]]
                    if class_id not in names:
                        raise ValueError(f"class id {class_id} tidak ada di names")
                    if not all(0 <= value <= 1 for value in coords):
                        raise ValueError("koordinat di luar 0..1")
                    if coords[2] <= 0 or coords[3] <= 0:
                        raise ValueError("lebar/tinggi bounding box harus > 0")
                    counts[class_id] += 1
                except ValueError as error:
                    invalid.append(f"{label_file}:{line_no}: {error}")

    print("\n--- RINGKASAN ---")
    print(f"Total images: {total_images}")
    print(f"Total label files: {total_label_files}")
    print(f"Empty label files: {total_empty_labels}")
    print(f"Missing label files: {len(missing_labels)}")
    print(f"Extra label files: {len(extra_labels)}")
    print(f"Total annotated objects: {sum(counts.values())}")
    print(f"Invalid rows: {len(invalid)}")
    for class_id, name in names.items():
        print(f"{class_id:>2} | {name:<16} | {counts[class_id]}")

    for item in invalid[:20]:
        print("INVALID:", item)
    for item in missing_labels[:10]:
        print("MISSING LABEL:", item)
    for item in extra_labels[:10]:
        print("EXTRA LABEL:", item)


if __name__ == "__main__":
    main()
