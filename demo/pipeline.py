from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class InstancePrediction:
    masks: np.ndarray
    elapsed_ms: float


def predict_instances(
    model: Any,
    image_rgb: np.ndarray,
    confidence: float = 0.25,
    image_size: int = 320,
) -> InstancePrediction:
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image with three channels.")

    height, width = image_rgb.shape[:2]
    started = perf_counter()
    results = model.predict(
        source=Image.fromarray(image_rgb, mode="RGB"),
        conf=confidence,
        imgsz=image_size,
        verbose=False,
    )
    if not results:
        raise RuntimeError("The public model returned no inference result.")

    result_masks = results[0].masks
    predicted: list[np.ndarray] = []
    if result_masks is not None:
        for polygon in result_masks.xy:
            points = np.asarray(polygon, dtype=np.float32)
            if points.ndim != 2 or points.shape[0] < 3:
                continue
            points[:, 0] = np.clip(points[:, 0], 0, width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, height - 1)
            raster = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(raster, [np.rint(points).astype(np.int32)], color=1)
            if raster.any():
                predicted.append(raster.astype(bool))

    masks = (
        np.stack(predicted, axis=0)
        if predicted
        else np.zeros((0, height, width), dtype=bool)
    )
    elapsed_ms = (perf_counter() - started) * 1000.0
    return InstancePrediction(masks=masks, elapsed_ms=elapsed_ms)


def union_mask(masks: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if masks.ndim != 3:
        raise ValueError("Instance masks must have shape (instances, height, width).")
    if masks.shape[0] == 0:
        return np.zeros(shape, dtype=bool)
    if masks.shape[1:] != shape:
        raise ValueError("Instance-mask dimensions do not match the image.")
    return masks.any(axis=0)


def mask_iou(predicted: np.ndarray, ground_truth: np.ndarray) -> float:
    if predicted.shape != ground_truth.shape:
        raise ValueError("Predicted and ground-truth masks must have matching shapes.")
    intersection = int(np.logical_and(predicted, ground_truth).sum())
    union = int(np.logical_or(predicted, ground_truth).sum())
    return intersection / union if union else 1.0
