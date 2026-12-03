"""Audit kebocoran data (Data Leakage) & anomali anotasi pada dataset YOLO APD.

Mengecek 3 jenis kebocoran yang membuat evaluasi bias atau confusion matrix kacau:
1. Exact Duplicate (SHA256 identik antara train dan val).
2. Near-Duplicate / Video Frame Leakage (Perceptual dHash terlalu mirip antara train dan val).
3. Intra-Image Conflict Leakage (kotak positif & negatif seperti boots + no_boots
   tumpang tindih tinggi pada objek yang sama di ground-truth label).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import cv2
import numpy as np
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
OPPOSITE_PAIRS = [
    (1, 2, "helmet vs no_helmet"),
    (3, 4, "vest vs no_vest"),
    (5, 6, "gloves vs no_gloves"),
    (7, 8, "boots vs no_boots"),
]


def load_yaml_dataset(config_file: str | Path):
    config_path = Path(config_file).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"YAML tidak ditemukan: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    root = Path(cfg.get("path", "."))
    if not root.is_absolute():
        root = (config_path.parent / root).resolve()
    return cfg, root


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash_image(path: Path, hash_size: int = 8) -> int | None:
    """Hitung 64-bit difference hash (dHash) untuk deteksi gambar hampir kembar."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    resized = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def yolo_to_xyxy(xc: float, yc: float, w: float, h: float):
    return (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)


def box_iou(b1, b2) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def collect_split_files(root: Path, split_rel: str):
    img_dir = Path(split_rel)
    if not img_dir.is_absolute():
        img_dir = (root / img_dir).resolve()
    parts = list(img_dir.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    lbl_dir = Path(*parts)

    images = sorted(
        p for p in img_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    return img_dir, lbl_dir, images


def check_gt_conflicts(lbl_dir: Path, iou_thresh: float = 0.50):
    conflicts = []
    for txt in sorted(lbl_dir.rglob("*.txt")):
        rows = []
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                cls_id = int(float(parts[0]))
                box = yolo_to_xyxy(*(float(v) for v in parts[1:]))
                rows.append((cls_id, box))
        for c_pos, c_neg, pair_name in OPPOSITE_PAIRS:
            pos_boxes = [b for c, b in rows if c == c_pos]
            neg_boxes = [b for c, b in rows if c == c_neg]
            for bp in pos_boxes:
                for bn in neg_boxes:
                    iou = box_iou(bp, bn)
                    if iou >= iou_thresh:
                        conflicts.append((txt.name, pair_name, round(iou, 3)))
    return conflicts


def main():
    parser = argparse.ArgumentParser(
        description="Audit kebocoran data train-val dan konflik anotasi ground-truth."
    )
    parser.add_argument(
        "--config",
        default="datasets/processed/construction-ppe-9class/data.yaml",
        help="Path ke data.yaml dataset.",
    )
    parser.add_argument(
        "--hamming-threshold",
        type=int,
        default=5,
        help="Batas jarak Hamming dHash (<=5 berarti gambar sangat mirip / potensi bocor).",
    )
    args = parser.parse_args()

    cfg, root = load_yaml_dataset(args.config)
    print("=" * 70)
    print("AUDIT DATA LEAKAGE & KONFLIK ANOTASI DATASET APD")
    print(f"Dataset root : {root}")
    print("=" * 70)

    _, train_lbl_dir, train_imgs = collect_split_files(root, cfg["train"])
    _, val_lbl_dir, val_imgs = collect_split_files(root, cfg["val"])

    print(f"Menghitung hash untuk {len(train_imgs)} train & {len(val_imgs)} val images...")
    train_sha = {p: sha256_file(p) for p in train_imgs}
    val_sha = {p: sha256_file(p) for p in val_imgs}

    sha_to_train = {}
    for p, h in train_sha.items():
        sha_to_train.setdefault(h, []).append(p)

    exact_leaks = []
    for vp, vh in val_sha.items():
        if vh in sha_to_train:
            exact_leaks.append((vp.name, [tp.name for tp in sha_to_train[vh]]))

    train_dhash = {p: dhash_image(p) for p in train_imgs}
    val_dhash = {p: dhash_image(p) for p in val_imgs}

    near_leaks = []
    for vp, vd in val_dhash.items():
        if vd is None:
            continue
        for tp, td in train_dhash.items():
            if td is None:
                continue
            dist = hamming_distance(vd, td)
            if dist <= args.hamming_threshold and train_sha[tp] != val_sha[vp]:
                near_leaks.append((vp.name, tp.name, dist))

    train_conflicts = check_gt_conflicts(train_lbl_dir)
    val_conflicts = check_gt_conflicts(val_lbl_dir)

    print("\n[1] DUPLIKASI IDENTIK ANTARA TRAIN & VAL (SHA256):")
    print(f"    Ditemukan: {len(exact_leaks)} pasang")
    for vname, tnames in exact_leaks[:10]:
        print(f"    - val/{vname} == train/{tnames}")

    print(f"\n[2] GAMBAR HAMPIR KEMBAR TRAIN vs VAL (dHash <= {args.hamming_threshold}):")
    print(f"    Ditemukan: {len(near_leaks)} pasang")
    for vname, tname, dist in near_leaks[:15]:
        print(f"    - val/{vname} <-> train/{tname} (hamming={dist})")

    print("\n[3] KONFLIK LABEL BERLAWANAN DI SATU OBJEK (IoU >= 0.50):")
    print(f"    Train conflicts : {len(train_conflicts)}")
    for fname, pair, iou in train_conflicts[:10]:
        print(f"    - train/{fname}: {pair} (IoU={iou})")
    print(f"    Val conflicts   : {len(val_conflicts)}")
    for fname, pair, iou in val_conflicts[:10]:
        print(f"    - val/{fname}: {pair} (IoU={iou})")

    print("\nKesimpulan:")
    if not exact_leaks and not near_leaks and not train_conflicts and not val_conflicts:
        print("  Dataset bersih dari kebocoran duplikasi train-val maupun konflik anotasi.")
    else:
        print("  Periksa daftar di atas jika ada pasangan gambar yang perlu dipindahkan ke split yang sama.")


if __name__ == "__main__":
    main()
