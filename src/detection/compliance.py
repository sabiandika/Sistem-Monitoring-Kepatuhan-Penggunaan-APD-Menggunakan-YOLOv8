from __future__ import annotations
from dataclasses import dataclass
from typing import Any

PPE_POSITIVE = {
    "helmet": "Helm",
    "vest": "Rompi",
    "gloves": "Sarung tangan",
    "boots": "Sepatu keselamatan",
}
PPE_NEGATIVE = {
    "no_helmet": "Tanpa helm",
    "no_vest": "Tanpa rompi",
    "no_gloves": "Tanpa sarung tangan",
    "no_boots": "Tanpa sepatu keselamatan",
}
EXPECTED_CLASSES = [
    "Person", "helmet", "no_helmet", "vest", "no_vest",
    "gloves", "no_gloves", "boots", "no_boots",
]


@dataclass
class Detection:
    cls_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]


def _center_inside(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> bool:
    x1, y1, x2, y2 = inner
    a1, b1, a2, b2 = outer
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return a1 <= cx <= a2 and b1 <= cy <= b2


def _best_conf_pct(items: list[Detection]) -> float:
    if not items:
        return 0.0
    return round(max(d.confidence for d in items) * 100.0, 1)


def assess_people(detections: list[Detection]) -> list[dict[str, Any]]:
    """Associate PPE detections to Person boxes by PPE-box center inclusion.

    Missing positive detections are NOT automatically treated as violations.
    Only explicit no_* detections can create an indication of non-compliance.
    Jika pada satu kategori masih ada deteksi positif & negatif berbeda titik
    (mis. tangan kiri pakai sarung tangan, tangan kanan tidak pakai), keduanya dicatat
    beserta persentase confidence tertingginya.
    """
    people = [d for d in detections if d.cls_name.lower() == "person"]
    results = []
    for idx, person in enumerate(people, start=1):
        attached = [
            d for d in detections
            if d is not person and _center_inside(d.xyxy, person.xyxy)
        ]
        present: dict[str, list[Detection]] = {k: [] for k in PPE_POSITIVE}
        absent: dict[str, list[Detection]] = {k: [] for k in PPE_POSITIVE}

        for d in attached:
            name = d.cls_name.lower()
            if name in PPE_POSITIVE:
                present[name].append(d)
            elif name in PPE_NEGATIVE:
                key = name[3:]
                absent[key].append(d)

        # Jika kategori tunggal (helmet/vest) punya sinyal ganda, menangkan confidence tertinggi
        for single_item in ("helmet", "vest"):
            if present[single_item] and absent[single_item]:
                if _best_conf_pct(present[single_item]) >= _best_conf_pct(absent[single_item]):
                    absent[single_item] = []
                else:
                    present[single_item] = []

        negative = [
            f"{PPE_NEGATIVE['no_' + k]} ({_best_conf_pct(absent[k]):.1f}%)"
            for k in PPE_POSITIVE
            if absent[k]
        ]
        missing_visual = [
            PPE_POSITIVE[k]
            for k in PPE_POSITIVE
            if not present[k] and not absent[k]
        ]

        if negative:
            status = "INDIKASI TIDAK PATUH"
            reason = "Terdeteksi kelas tanpa APD: " + ", ".join(negative)
        elif not missing_visual:
            status = "PATUH"
            reason = "Keempat jenis APD terdeteksi pada area bounding box pekerja."
        else:
            status = "TIDAK DAPAT DINILAI"
            reason = "Belum ada bukti visual yang cukup untuk: " + ", ".join(missing_visual)

        ppe_status = {}
        ppe_detail = {}
        for k, label_id in PPE_POSITIVE.items():
            pos_pct = _best_conf_pct(present[k])
            neg_pct = _best_conf_pct(absent[k])
            if absent[k]:
                ppe_status[label_id] = "Tanpa APD terdeteksi"
                ppe_detail[label_id] = f"Tidak pakai ({neg_pct:.1f}%)"
            elif present[k]:
                ppe_status[label_id] = "Terdeteksi"
                ppe_detail[label_id] = f"Pakai ({pos_pct:.1f}%)"
            else:
                ppe_status[label_id] = "Tidak terkonfirmasi"
                ppe_detail[label_id] = "Tidak terlihat (-)"

        results.append({
            "person": idx,
            "status": status,
            "reason": reason,
            "ppe": ppe_status,
            "ppe_detail": ppe_detail,
            "box": person.xyxy,
            "confidence": person.confidence,
            "confidence_pct": round(person.confidence * 100.0, 1),
        })
    return results
