from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from demo.pipeline import mask_iou, predict_instances, union_mask
from demo.synth_grains import generate_scene


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "public_instances.onnx"
METRICS_PATH = Path(__file__).resolve().parent / "synthetic_metrics.json"
EVALUATION_SEED = 20261213
EVALUATION_IMAGE_COUNT = 20


def evaluate_fixed_set(
    model: Any,
    image_count: int = EVALUATION_IMAGE_COUNT,
    seed: int = EVALUATION_SEED,
) -> dict[str, float | int | str]:
    if image_count < 1:
        raise ValueError("The fixed evaluation set must contain at least one image.")

    count_errors: list[float] = []
    area_errors_pp: list[float] = []
    mask_ious: list[float] = []
    exact_count_matches = 0

    for image_index in range(image_count):
        scene = generate_scene(seed + image_index)
        prediction = predict_instances(model, scene.image_rgb)
        predicted_union = union_mask(prediction.masks, scene.image_rgb.shape[:2])
        truth_union = scene.instance_masks.any(axis=0)

        predicted_count = int(prediction.masks.shape[0])
        truth_count = int(scene.instance_masks.shape[0])
        predicted_area_fraction = float(predicted_union.mean())
        truth_area_fraction = float(truth_union.mean())

        count_errors.append(abs(predicted_count - truth_count))
        area_errors_pp.append(abs(predicted_area_fraction - truth_area_fraction) * 100.0)
        mask_ious.append(mask_iou(predicted_union, truth_union))
        exact_count_matches += int(predicted_count == truth_count)

    return {
        "evaluation": "public one-class model on synthetic grain images",
        "seed": seed,
        "image_count": image_count,
        "mean_absolute_count_error_instances_per_image": float(np.mean(count_errors)),
        "exact_count_match_percent": exact_count_matches / image_count * 100.0,
        "mean_absolute_area_fraction_error_percentage_points": float(np.mean(area_errors_pp)),
        "mean_foreground_mask_iou": float(np.mean(mask_ious)),
    }


def run() -> dict[str, float | int | str]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Public instance model not found: {MODEL_PATH}")
    from ultralytics import YOLO

    model = YOLO(str(MODEL_PATH), task="segment")
    metrics = evaluate_fixed_set(model)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
