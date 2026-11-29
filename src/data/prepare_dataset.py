from pathlib import Path
from collections import Counter
import argparse
import shutil
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Urutan kelas final yang disepakati untuk penelitian APD.
TARGET_CLASSES = [
    "Person",
    "helmet",
    "no_helmet",
    "vest",
    "no_vest",
    "gloves",
    "no_gloves",
    "boots",
    "no_boots",
]


def load_config(config_file):
    config_path = Path(config_file).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"YAML sumber tidak ditemukan: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    dataset_root = Path(config["path"])
    if not dataset_root.is_absolute():
        dataset_root = (config_path.parent / dataset_root).resolve()

    raw_names = config["names"]
    if isinstance(raw_names, list):
        names = {i: str(name) for i, name in enumerate(raw_names)}
    else:
        names = {int(class_id): str(name) for class_id, name in raw_names.items()}

    return config_path, config, dataset_root, names


def get_image_label_dirs(dataset_root, split_value):
    image_dir = Path(split_value)
    if not image_dir.is_absolute():
        image_dir = dataset_root / image_dir
    image_dir = image_dir.resolve()

    parts = list(image_dir.parts)
    if "images" not in parts:
        raise ValueError(
            f"Path split harus mengandung folder 'images': {image_dir}"
        )

    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    label_dir = Path(*parts)
    return image_dir, label_dir


def main():
    parser = argparse.ArgumentParser(
        description="Membuat dataset APD 9 kelas tanpa mengubah dataset raw."
    )
    parser.add_argument(
        "--config",
        default="configs/datasets/construction_ppe.yaml",
        help="Path YAML dataset sumber 12 kelas.",
    )
    parser.add_argument(
        "--output",
        default="datasets/processed/construction-ppe-9class",
        help="Folder output dataset hasil preprocessing.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Hapus dan buat ulang folder output jika sudah ada.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    config_file = Path(args.config)
    if not config_file.is_absolute():
        config_file = project_root / config_file

    output_root = Path(args.output)
    if not output_root.is_absolute():
        output_root = project_root / output_root
    output_root = output_root.resolve()

    config_path, config, source_root, source_names = load_config(config_file)

    missing_classes = [name for name in TARGET_CLASSES if name not in source_names.values()]
    if missing_classes:
        raise ValueError(
            "Kelas target tidak ditemukan pada YAML sumber: "
            + ", ".join(missing_classes)
        )

    old_id_by_name = {name: class_id for class_id, name in source_names.items()}
    new_id_by_name = {name: new_id for new_id, name in enumerate(TARGET_CLASSES)}
    id_mapping = {
        old_id_by_name[name]: new_id_by_name[name]
        for name in TARGET_CLASSES
    }

    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Folder output sudah ada: {output_root}\n"
                "Periksa isinya atau jalankan ulang dengan --overwrite."
            )
        shutil.rmtree(output_root)

    print("=" * 65)
    print("PREPROCESSING DATASET APD: 12 KELAS -> 9 KELAS")
    print("=" * 65)
    print(f"Dataset sumber : {source_root}")
    print(f"Output         : {output_root}")
    print(f"Kelas target   : {TARGET_CLASSES}")
    print(f"Pemetaan ID    : {id_mapping}")
    print("-" * 65)

    total_images = 0
    total_kept_objects = Counter()
    total_removed_objects = Counter()
    empty_after_filter = 0
    split_summary = {}

    for split in ("train", "val"):
        if split not in config:
            raise ValueError(f"Split '{split}' tidak ditemukan pada YAML sumber.")

        source_images, source_labels = get_image_label_dirs(source_root, config[split])
        if not source_images.is_dir():
            raise FileNotFoundError(f"Folder gambar {split} tidak ditemukan: {source_images}")
        if not source_labels.is_dir():
            raise FileNotFoundError(f"Folder label {split} tidak ditemukan: {source_labels}")

        images = sorted(
            path for path in source_images.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        output_images = output_root / "images" / split
        output_labels = output_root / "labels" / split
        kept_images = 0
        kept_objects = 0
        removed_objects = 0
        empty_images = 0

        for image_path in images:
            relative_path = image_path.relative_to(source_images)
            label_path = (source_labels / relative_path).with_suffix(".txt")

            destination_image = output_images / relative_path
            destination_label = (output_labels / relative_path).with_suffix(".txt")
            destination_image.parent.mkdir(parents=True, exist_ok=True)
            destination_label.parent.mkdir(parents=True, exist_ok=True)

            shutil.copy2(image_path, destination_image)

            retained_rows = []
            if label_path.is_file():
                lines = label_path.read_text(encoding="utf-8").splitlines()
                for line_number, line in enumerate(lines, start=1):
                    values = line.split()
                    if not values:
                        continue
                    if len(values) != 5:
                        raise ValueError(
                            f"Format label tidak valid: {label_path}:{line_number}"
                        )

                    try:
                        old_class_id = int(float(values[0]))
                        coords = [float(value) for value in values[1:]]
                    except ValueError as error:
                        raise ValueError(
                            f"Nilai label bukan angka: {label_path}:{line_number}"
                        ) from error

                    if old_class_id not in source_names:
                        raise ValueError(
                            f"Class ID {old_class_id} tidak ada di YAML: "
                            f"{label_path}:{line_number}"
                        )
                    if not all(0.0 <= value <= 1.0 for value in coords):
                        raise ValueError(
                            f"Koordinat di luar rentang 0..1: "
                            f"{label_path}:{line_number}"
                        )
                    if coords[2] <= 0 or coords[3] <= 0:
                        raise ValueError(
                            f"Lebar/tinggi bounding box harus > 0: "
                            f"{label_path}:{line_number}"
                        )

                    if old_class_id in id_mapping:
                        new_class_id = id_mapping[old_class_id]
                        retained_rows.append(
                            f"{new_class_id} " + " ".join(values[1:])
                        )
                        total_kept_objects[new_class_id] += 1
                        kept_objects += 1
                    else:
                        total_removed_objects[old_class_id] += 1
                        removed_objects += 1

            # Tetap buat file label kosong untuk gambar tanpa objek target.
            destination_label.write_text(
                "\n".join(retained_rows) + ("\n" if retained_rows else ""),
                encoding="utf-8",
            )

            if not retained_rows:
                empty_after_filter += 1
                empty_images += 1

            kept_images += 1
            total_images += 1

        split_summary[split] = {
            "images": kept_images,
            "retained_objects": kept_objects,
            "removed_objects": removed_objects,
            "empty_labels_after_filter": empty_images,
        }
        print(
            f"{split.upper():5} | images={kept_images:4} | "
            f"objek dipertahankan={kept_objects:5} | "
            f"objek dibuang={removed_objects:5} | "
            f"label kosong={empty_images:4}"
        )

    output_yaml = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "names": TARGET_CLASSES,
    }
    yaml_output_path = output_root / "data.yaml"
    with yaml_output_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(output_yaml, file, sort_keys=False, allow_unicode=True)

    print("-" * 65)
    print(f"Total gambar              : {total_images}")
    print(f"Total objek dipertahankan : {sum(total_kept_objects.values())}")
    print(f"Total objek dibuang       : {sum(total_removed_objects.values())}")
    print(f"Gambar tanpa label target : {empty_after_filter}")
    print(f"YAML dataset baru         : {yaml_output_path}")
    print("\nJumlah objek per kelas baru:")
    for class_id, class_name in enumerate(TARGET_CLASSES):
        print(f"{class_id:2} | {class_name:<12} | {total_kept_objects[class_id]}")

    print("\nPreprocessing selesai. Dataset raw tidak diubah.")


if __name__ == "__main__":
    main()
