from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any


MINERAL_CLASS_CODES = ("g", "gs", "il", "r", "z")
MINERAL_CLASS_NAMES = {
    "g": "garnet",
    "gs": "green silica",
    "il": "ilmenite",
    "r": "rutile",
    "z": "zircon",
}


def map_class_ids(class_ids: Iterable[int]) -> list[str]:
    """Map original mineral classifier IDs to their published class names."""
    names = tuple(MINERAL_CLASS_NAMES.values())
    mapped = []
    for class_id in class_ids:
        index = int(class_id)
        if not 0 <= index < len(names):
            raise ValueError(f"Unknown mineral class ID: {index}")
        mapped.append(names[index])
    return mapped


def classify_mineral_image(model: Any, image_path: str | Path) -> list[dict[str, Any]]:
    """Return original class labels for predictions from a supplied mineral model."""
    results = model.predict(str(image_path), verbose=False)
    if not results:
        raise RuntimeError("The classifier returned no inference result.")
    boxes = results[0].boxes
    if boxes is None:
        return []

    class_ids = boxes.cls.detach().cpu().tolist()
    confidences = boxes.conf.detach().cpu().tolist()
    names = map_class_ids(class_ids)
    return [
        {"class_id": int(class_id), "class_name": name, "confidence": float(confidence)}
        for class_id, name, confidence in zip(class_ids, names, confidences)
    ]
