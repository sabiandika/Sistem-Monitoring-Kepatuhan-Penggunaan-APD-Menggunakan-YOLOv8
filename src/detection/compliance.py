from __future__ import annotations
from dataclasses import dataclass
from typing import Any

PPE_POSITIVE = {"helmet": "Helm", "vest": "Rompi", "gloves": "Sarung tangan", "boots": "Sepatu keselamatan"}
PPE_NEGATIVE = {"no_helmet": "Tanpa helm", "no_vest": "Tanpa rompi", "no_gloves": "Tanpa sarung tangan", "no_boots": "Tanpa sepatu keselamatan"}
EXPECTED_CLASSES = ["Person", "helmet", "no_helmet", "vest", "no_vest", "gloves", "no_gloves", "boots", "no_boots"]

@dataclass
class Detection:
    cls_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]

def _center_inside(inner, outer):
    x1,y1,x2,y2 = inner
    a1,b1,a2,b2 = outer
    cx,cy=(x1+x2)/2,(y1+y2)/2
    return a1 <= cx <= a2 and b1 <= cy <= b2

def assess_people(detections: list[Detection]) -> list[dict[str, Any]]:
    """Associate PPE detections to Person boxes by PPE-box center inclusion.

    Missing positive detections are NOT automatically treated as violations.
    Only explicit no_* detections can create an indication of non-compliance.
    """
    people = [d for d in detections if d.cls_name.lower() == "person"]
    results=[]
    for idx, person in enumerate(people, start=1):
        attached=[d for d in detections if d is not person and _center_inside(d.xyxy, person.xyxy)]
        present={k: [] for k in PPE_POSITIVE}
        absent={k: [] for k in PPE_POSITIVE}
        for d in attached:
            name=d.cls_name.lower()
            if name in PPE_POSITIVE: present[name].append(d)
            elif name in PPE_NEGATIVE:
                key=name[3:]
                absent[key].append(d)
        negative=[PPE_NEGATIVE["no_"+k] for k in PPE_POSITIVE if absent[k]]
        missing_visual=[PPE_POSITIVE[k] for k in PPE_POSITIVE if not present[k] and not absent[k]]
        if negative:
            status="INDIKASI TIDAK PATUH"
            reason="Terdeteksi kelas tanpa APD: " + ", ".join(negative)
        elif not missing_visual:
            status="PATUH"
            reason="Keempat jenis APD terdeteksi pada area bounding box pekerja."
        else:
            status="TIDAK DAPAT DINILAI"
            reason="Belum ada bukti visual yang cukup untuk: " + ", ".join(missing_visual)
        results.append({
            "person": idx, "status": status, "reason": reason,
            "ppe": {PPE_POSITIVE[k]: ("Terdeteksi" if present[k] else ("Tanpa APD terdeteksi" if absent[k] else "Tidak terkonfirmasi")) for k in PPE_POSITIVE},
            "box": person.xyxy, "confidence": person.confidence
        })
    return results
