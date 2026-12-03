"""Post-processing deteksi APD untuk mencegah 'kebocoran' prediksi antar kelas.

Menangani masalah umum pada deteksi pasangan kelas berlawanan (make vs tidak pakai):
1. Pairwise Mutually-Exclusive NMS:
   Mencegah satu objek yang sama (mis. satu sepatu atau satu tangan) terdeteksi ganda
   sebagai `boots` sekaligus `no_boots`, atau `gloves` sekaligus `no_gloves`.
2. Anatomical Zone Filtering:
   Memastikan posisi vertikal APD masuk akal terhadap kotak `Person` (mis. `helmet` tidak
   muncul di area kaki, `boots` tidak muncul di area kepala).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.compliance import Detection

OPPOSITE_CLASS_PAIRS: list[tuple[str, str]] = [
    ("helmet", "no_helmet"),
    ("vest", "no_vest"),
    ("gloves", "no_gloves"),
    ("boots", "no_boots"),
]

# Rentang posisi relatif titik tengah vertikal (cy) di dalam kotak Person (0.0 = atas kepala, 1.0 = telapak kaki).
# Dibuat cukup longgar agar pekerja yang membungkuk / jongkok tetap valid.
ANATOMICAL_Y_RANGES: dict[str, tuple[float, float]] = {
    "helmet": (-0.08, 0.50),
    "no_helmet": (-0.08, 0.50),
    "vest": (0.10, 0.80),
    "no_vest": (0.10, 0.80),
    "gloves": (0.05, 0.92),
    "no_gloves": (0.05, 0.92),
    "boots": (0.45, 1.08),
    "no_boots": (0.45, 1.08),
}


def box_area(xyxy: tuple[float, float, float, float]) -> float:
    return max(0.0, xyxy[2] - xyxy[0]) * max(0.0, xyxy[3] - xyxy[1])


def box_iou_and_min_ioa(
    b1: tuple[float, float, float, float],
    b2: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Kembalikan (IoU, IoA_terhadap_kotak_terkecil)."""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0, 0.0
    a1 = box_area(b1)
    a2 = box_area(b2)
    union = a1 + a2 - inter
    min_area = min(a1, a2)
    iou = inter / union if union > 0 else 0.0
    min_ioa = inter / min_area if min_area > 0 else 0.0
    return iou, min_ioa


def suppress_same_and_opposite_conflicts(
    detections: Iterable[Detection],
    iou_threshold: float = 0.40,
    min_ioa_threshold: float = 0.65,
) -> list[Detection]:
    """Hapus kotak duplikat yang saling bertabrakan pada kelas sama atau pasangan berlawanan (`X` vs `no_X`)."""
    opposite_map: dict[str, str] = {}
    for pos_cls, neg_cls in OPPOSITE_CLASS_PAIRS:
        opposite_map[pos_cls] = neg_cls
        opposite_map[neg_cls] = pos_cls

    sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []

    for cand in sorted_dets:
        cand_cls = cand.cls_name.lower()
        conflict = False
        for prev in kept:
            prev_cls = prev.cls_name.lower()
            is_same_or_opposite = (
                cand_cls == prev_cls
                or opposite_map.get(cand_cls) == prev_cls
            )
            if not is_same_or_opposite:
                continue
            iou, min_ioa = box_iou_and_min_ioa(cand.xyxy, prev.xyxy)
            if iou >= iou_threshold or min_ioa >= min_ioa_threshold:
                conflict = True
                break
        if not conflict:
            kept.append(cand)

    return kept


def filter_anatomical_outliers(detections: Iterable[Detection]) -> list[Detection]:
    """Buang prediksi APD yang posisinya mustahil secara anatomis di dalam kotak Person."""
    dets = list(detections)
    people = [d for d in dets if d.cls_name.lower() == "person"]
    if not people:
        return dets

    filtered: list[Detection] = []
    for d in dets:
        cls_lower = d.cls_name.lower()
        if cls_lower == "person" or cls_lower not in ANATOMICAL_Y_RANGES:
            filtered.append(d)
            continue

        cx = (d.xyxy[0] + d.xyxy[2]) / 2.0
        cy = (d.xyxy[1] + d.xyxy[3]) / 2.0
        containing_people = [
            p for p in people
            if p.xyxy[0] <= cx <= p.xyxy[2] and p.xyxy[1] <= cy <= p.xyxy[3]
        ]
        # Jika tidak berada di dalam kotak Person mana pun, biarkan apa adanya
        if not containing_people:
            filtered.append(d)
            continue

        y_min_rel, y_max_rel = ANATOMICAL_Y_RANGES[cls_lower]
        valid_for_any_person = False
        for p in containing_people:
            p_height = max(1.0, p.xyxy[3] - p.xyxy[1])
            rel_y = (cy - p.xyxy[1]) / p_height
            if y_min_rel <= rel_y <= y_max_rel:
                valid_for_any_person = True
                break

        if valid_for_any_person:
            filtered.append(d)

    return filtered


def clean_detections(
    detections: Iterable[Detection],
    resolve_conflicts: bool = True,
    anatomical_check: bool = True,
    iou_threshold: float = 0.40,
) -> list[Detection]:
    """Pipeline pembersihan prediksi untuk menekan kebocoran kelas pada inferensi."""
    result = list(detections)
    if resolve_conflicts:
        result = suppress_same_and_opposite_conflicts(
            result, iou_threshold=iou_threshold
        )
    if anatomical_check:
        result = filter_anatomical_outliers(result)
    return result
