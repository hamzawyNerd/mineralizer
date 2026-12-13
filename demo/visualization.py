from __future__ import annotations

import numpy as np

from demo.synth_grains import CLASS_COLORS


INSTANCE_COLORS = (
    (55, 205, 255),
    (244, 115, 77),
    (148, 105, 255),
    (255, 196, 74),
    (62, 226, 180),
    (255, 105, 180),
    (154, 224, 85),
)


def overlay_masks(
    image_rgb: np.ndarray,
    masks: np.ndarray,
    class_ids: np.ndarray | None = None,
    alpha: float = 0.48,
) -> np.ndarray:
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image.")
    if masks.ndim != 3 or masks.shape[1:] != image_rgb.shape[:2]:
        raise ValueError("Masks must match the image dimensions.")
    if class_ids is not None and len(class_ids) != masks.shape[0]:
        raise ValueError("Each mask must have one matching class ID.")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("Overlay alpha must be between zero and one.")

    overlay = image_rgb.astype(np.float32).copy()
    for index, mask in enumerate(masks):
        if class_ids is None:
            color = INSTANCE_COLORS[index % len(INSTANCE_COLORS)]
        else:
            class_id = int(class_ids[index])
            if not 0 <= class_id < len(CLASS_COLORS):
                raise ValueError(f"Unknown synthetic class ID: {class_id}")
            color = CLASS_COLORS[class_id]
        overlay[mask] = (1.0 - alpha) * overlay[mask] + alpha * np.asarray(color)
    return np.clip(overlay, 0, 255).astype(np.uint8)
