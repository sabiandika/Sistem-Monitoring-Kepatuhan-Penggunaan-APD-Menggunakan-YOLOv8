from pathlib import Path
from collections import Counter
import argparse
import shutil
import math
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

TARGET_CLASSES = [
    "Person", "helmet", "no_helmet", "vest", "no_vest",
    "gloves", "no_gloves", "boots", "no_boots",
]


def load_config(config_file):
    config_path = Path(config_file).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"YAML sumber tidak ditemukan: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if "path" not in config or "names" not in config:
        raise ValueError("YAML sumber wajib memiliki 'path' dan 'names'.")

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
        raise ValueError(f"Path split harus mengandung folder 'images': {image_dir}")

    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return image_dir, Path(*parts)


def validate_label_row(values, label_path, line_number, source_names):
    if len(values) != 5:
        raise ValueError(f"Format label bukan 5 kolom: {label_path}:{line_number}")

    try:
        class_value = float(values[0])
        coords = [float(value) for value in values[1:]]
    except ValueError as error:
        raise ValueError(f"Label bukan angka: {label_path}:{line_number}") from error

    if not math.isfinite(class_value) or class_value != int(class_value):
        raise ValueError(f"Class ID tidak valid: {label_path}:{line_number}")

    class_id = int(class_value)
    if class_id not in source_names:
        raise ValueError(f"Class ID {class_id} tidak ada di YAML: {label_path}:{line_number}")

    if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in coords):
        raise ValueError(f"Koordinat harus finite dan berada di 0..1: {label_path}:{line_number}")
    if coords[2] <= 0 or coords[3] <= 0:
        raise ValueError(f"Lebar/tinggi bounding box harus > 0: {label_path}:{line_number}")

    return class_id


def main():
    parser = argparse.ArgumentParser(
        description="Membuat dataset eksperimen APD 9 kelas tanpa mengubah dataset raw."
    )
    parser.add_argument("--config", default="configs/datasets/construction_ppe.yaml")
    parser.add_argument("--output", default="datasets/processed/construction-ppe-9class")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Hapus dan bangun ulang folder output. Gunakan hanya jika memang ingin regenerasi."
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

    _, config, source_root, source_names = load_config(config_file)

    missing_classes = [name for name in TARGET_CLASSES if name not in source_names.values()]
    if missing_classes:
        raise ValueError("Kelas target tidak ditemukan pada YAML sumber: " + ", ".join(missing_classes))

    if not source_root.is_dir():
        raise FileNotFoundError(f"Folder dataset sumber tidak ditemukan: {source_root}")

    old_id_by_name = {name: class_id for class_id, name in source_names.items()}
    new_id_by_name = {name: new_id for new_id, name in enumerate(TARGET_CLASSES)}
    id_mapping = {old_id_by_name[name]: new_id_by_name[name] for name in TARGET_CLASSES}

    if output_root.exists():
        if not args.overwrite:
            existing_yaml = output_root / "data.yaml"
            if existing_yaml.is_file():
                print(f"Dataset hasil preprocessing sudah tersedia: {output_root}")
                print("Tidak ada file yang diubah. Lanjutkan pemeriksaan dengan:")
                print("python src/data/inspect_dataset.py --config datasets/processed/construction-ppe-9class/data.yaml")
                print("Jika memang ingin membangun ulang, tambahkan --overwrite.")
                return
            raise FileExistsError(
                f"Folder output sudah ada tetapi data.yaml tidak ditemukan: {output_root}\n"
                "Periksa folder tersebut secara manual sebelum menghapus atau mengganti isinya."
            )
        shutil.rmtree(output_root)

    print("=" * 65)
    print("PREPROCESSING DATASET APD: 12 KELAS -> 9 KELAS")
    print(f"Dataset sumber : {source_root}")
    print(f"Output         : {output_root}")
    print(f"Pemetaan ID    : {id_mapping}")
    print("=" * 65)

    total_images = 0
    total_kept = Counter()
    total_removed = Counter()
    total_empty = 0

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
        if not images:
            raise ValueError(f"Tidak ada gambar pada split {split}: {source_images}")

        kept_objects = removed_objects = empty_images = 0
        for image_path in images:
            relative_path = image_path.relative_to(source_images)
            label_path = (source_labels / relative_path).with_suffix(".txt")
            if not label_path.is_file():
                raise FileNotFoundError(
                    f"Label sumber tidak ditemukan untuk gambar: {image_path}\n"
                    f"Seharusnya ada: {label_path}"
                )

            destination_image = output_root / "images" / split / relative_path
            destination_label = (output_root / "labels" / split / relative_path).with_suffix(".txt")
            destination_image.parent.mkdir(parents=True, exist_ok=True)
            destination_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, destination_image)

            retained_rows = []
            lines = label_path.read_text(encoding="utf-8").splitlines()
            for line_number, line in enumerate(lines, start=1):
                values = line.split()
                if not values:
                    continue

                old_class_id = validate_label_row(values, label_path, line_number, source_names)
                if old_class_id in id_mapping:
                    new_id = id_mapping[old_class_id]
                    retained_rows.append(f"{new_id} " + " ".join(values[1:]))
                    total_kept[new_id] += 1
                    kept_objects += 1
                else:
                    total_removed[old_class_id] += 1
                    removed_objects += 1

            destination_label.write_text(
                "\n".join(retained_rows) + ("\n" if retained_rows else ""),
                encoding="utf-8",
            )
            if not retained_rows:
                empty_images += 1
                total_empty += 1
            total_images += 1

        print(
            f"{split.upper():5} | images={len(images):4} | "
            f"objek dipertahankan={kept_objects:5} | "
            f"objek dibuang={removed_objects:5} | label kosong={empty_images:4}"
        )

    output_yaml = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "names": TARGET_CLASSES,
    }
    with (output_root / "data.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(output_yaml, file, sort_keys=False, allow_unicode=True)

    print("-" * 65)
    print(f"Total gambar              : {total_images}")
    print(f"Total objek dipertahankan : {sum(total_kept.values())}")
    print(f"Total objek dibuang       : {sum(total_removed.values())}")
    print(f"Gambar tanpa label target : {total_empty}")
    print("\nJumlah objek per kelas:")
    for class_id, class_name in enumerate(TARGET_CLASSES):
        print(f"{class_id:2} | {class_name:<12} | {total_kept[class_id]}")
    print("\nSelesai. Dataset raw tidak diubah.")


if __name__ == "__main__":
    main()
