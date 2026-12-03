"""Penyeimbang Kelas Minoritas (Oversampling Training Split) untuk Dataset APD 9 Kelas.

Masalah utama pada confusion matrix baseline:
- Kelas negatif (`no_vest`, `no_boots`, `no_helmet`, `no_gloves`) jauh lebih sedikit
  dibanding kelas positif (`boots` 2484 vs `no_boots` 747; `vest` 1816 vs `no_vest` 567).
- Akibatnya model cenderung menebak kelas mayoritas (mis. 19% `no_boots` terbaca `boots`,
  12% `no_vest` terbaca `vest`).

Solusi di script ini:
- Membuat dataset baru `datasets/processed/construction-ppe-9class-balanced`
- HANYA meng-oversample gambar pada split `train` yang mengandung kelas minoritas (`no_*`)
  tanpa menyentuh split `val` sedikit pun (agar 0% data leakage ke validasi!).
- Ultralytics akan mengaplikasikan augmentasi acak (Mosaic, MixUp, HSV, Flip, Scale)
  yang berbeda pada setiap salinan saat training.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shutil
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_CLASSES = [
    "Person", "helmet", "no_helmet", "vest", "no_vest",
    "gloves", "no_gloves", "boots", "no_boots",
]

# Kelas minoritas yang sering bocor di confusion matrix beserta bobot prioritas duplikasi:
MINORITY_WEIGHTS = {
    4: 2,  # no_vest (paling sedikit: ~437 di train)
    8: 2,  # no_boots (~569 di train, 19% bocor ke boots)
    2: 1,  # no_helmet (~634 di train, 23% lolos ke background)
    6: 1,  # no_gloves (~839 di train, 24% lolos ke background)
}


def read_class_counts(label_path: Path) -> Counter:
    counts: Counter = Counter()
    if not label_path.is_file():
        return counts
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5:
            counts[int(float(parts[0]))] += 1
    return counts


def compute_repeat_factor(img_counts: Counter, max_repeat: int = 3) -> int:
    """Tentukan berapa kali gambar train perlu diulang (1 = tidak diulang, s.d. max_repeat)."""
    score = 0
    for cls_id, weight in MINORITY_WEIGHTS.items():
        if img_counts[cls_id] > 0:
            score += weight * min(img_counts[cls_id], 2)

    # Hindari menduplikasi berlebihan gambar yang punya terlalu banyak kelas mayoritas murni
    majority_sum = img_counts[1] + img_counts[3] + img_counts[5] + img_counts[7]
    minority_sum = img_counts[2] + img_counts[4] + img_counts[6] + img_counts[8]
    if minority_sum == 0:
        return 1
    if score >= 4 and minority_sum >= majority_sum * 0.4:
        return min(max_repeat, 3)
    if score >= 2:
        return min(max_repeat, 2)
    return 1


def main():
    parser = argparse.ArgumentParser(
        description="Buat dataset 9 kelas dengan oversampling kelas minoritas (no_*) khusus split train."
    )
    parser.add_argument(
        "--source",
        default="datasets/processed/construction-ppe-9class",
        help="Folder dataset 9 kelas sumber.",
    )
    parser.add_argument(
        "--output",
        default="datasets/processed/construction-ppe-9class-balanced",
        help="Folder output dataset 9 kelas yang sudah diseimbangkan.",
    )
    parser.add_argument(
        "--max-repeat",
        type=int,
        default=3,
        help="Batas maksimum pengulangan per gambar minoritas di split train.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Timpa folder output jika sudah ada.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    src_root = (project_root / args.source).resolve()
    out_root = (project_root / args.output).resolve()

    if not (src_root / "data.yaml").is_file():
        raise FileNotFoundError(
            f"Dataset 9 kelas sumber belum ditemukan di {src_root}.\n"
            "Jalankan `python src/data/prepare_dataset.py` terlebih dahulu."
        )

    if out_root.exists():
        if not args.overwrite:
            print(f"Dataset balanced sudah tersedia: {out_root}")
            print("Gunakan --overwrite jika ingin membangun ulang.")
            return
        shutil.rmtree(out_root)

    before_train = Counter()
    after_train = Counter()
    val_counts = Counter()

    # 1. Salin dan oversample TRAIN
    train_img_src = src_root / "images" / "train"
    train_lbl_src = src_root / "labels" / "train"
    train_img_out = out_root / "images" / "train"
    train_lbl_out = out_root / "labels" / "train"
    train_img_out.mkdir(parents=True, exist_ok=True)
    train_lbl_out.mkdir(parents=True, exist_ok=True)

    orig_train_files = 0
    final_train_files = 0

    for img_path in sorted(train_img_src.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = img_path.relative_to(train_img_src)
        lbl_path = (train_lbl_src / rel).with_suffix(".txt")
        counts = read_class_counts(lbl_path)
        before_train.update(counts)
        orig_train_files += 1

        repeat = compute_repeat_factor(counts, max_repeat=args.max_repeat)
        for idx in range(repeat):
            if idx == 0:
                dst_img = train_img_out / rel
                dst_lbl = (train_lbl_out / rel).with_suffix(".txt")
            else:
                stem_rep = f"{rel.stem}_dup{idx}"
                dst_img = train_img_out / rel.with_name(stem_rep + img_path.suffix)
                dst_lbl = train_lbl_out / rel.with_name(stem_rep + ".txt")

            dst_img.parent.mkdir(parents=True, exist_ok=True)
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_path, dst_img)
            if lbl_path.is_file():
                shutil.copy2(lbl_path, dst_lbl)
            after_train.update(counts)
            final_train_files += 1

    # 2. Salin VAL 100% murni tanpa modifikasi (0% data leakage!)
    val_img_src = src_root / "images" / "val"
    val_lbl_src = src_root / "labels" / "val"
    val_img_out = out_root / "images" / "val"
    val_lbl_out = out_root / "labels" / "val"
    shutil.copytree(val_img_src, val_img_out)
    shutil.copytree(val_lbl_src, val_lbl_out)

    for lbl_path in sorted(val_lbl_out.rglob("*.txt")):
        val_counts.update(read_class_counts(lbl_path))

    out_yaml = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "names": TARGET_CLASSES,
    }
    with (out_root / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(out_yaml, f, sort_keys=False, allow_unicode=True)

    print("=" * 72)
    print("DATASET BALANCING SELESAI (TRAIN OVERSAMPLED, VAL TETAP MURNI)")
    print(f"Output         : {out_root}")
    print(f"Gambar Train   : {orig_train_files} -> {final_train_files} gambar")
    print("=" * 72)
    print(f"{'ID':>2} | {'Kelas':<12} | {'Train Awal':>10} | {'Train Baru':>10} | {'Val (Murni)':>11}")
    print("-" * 72)
    for cid, cname in enumerate(TARGET_CLASSES):
        print(
            f"{cid:>2} | {cname:<12} | {before_train[cid]:>10} | "
            f"{after_train[cid]:>10} | {val_counts[cid]:>11}"
        )


if __name__ == "__main__":
    main()
