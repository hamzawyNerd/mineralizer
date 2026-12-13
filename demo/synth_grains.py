from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class GrainClass:
    name: str
    rgb: tuple[int, int, int]
    radius_mean: float
    radius_std: float


GRAIN_CLASSES = (
    GrainClass("garnet", (142, 43, 61), 39.0, 7.0),
    GrainClass("green silica", (58, 145, 98), 33.0, 6.0),
    GrainClass("ilmenite", (62, 78, 89), 28.0, 5.0),
    GrainClass("rutile", (197, 108, 38), 24.0, 4.5),
    GrainClass("zircon", (203, 187, 119), 20.0, 4.0),
)
CLASS_NAMES = tuple(spec.name for spec in GRAIN_CLASSES)
CLASS_COLORS = tuple(spec.rgb for spec in GRAIN_CLASSES)


@dataclass(frozen=True)
class SyntheticScene:
    image_rgb: np.ndarray
    instance_masks: np.ndarray
    instance_class_ids: np.ndarray
    ground_truth_table: list[dict[str, float | int | str]]
    composition_percent: dict[str, float]
    overlap_pairs: int
    seed: int


def _polygon(
    center_x: float,
    center_y: float,
    radius_x: float,
    radius_y: float,
    rng: np.random.Generator,
) -> np.ndarray:
    vertex_count = int(rng.integers(11, 19))
    angles = np.linspace(0.0, 2.0 * np.pi, vertex_count, endpoint=False)
    angles += rng.uniform(-0.12, 0.12, size=vertex_count)
    radii = np.clip(rng.normal(1.0, 0.12, size=vertex_count), 0.72, 1.28)
    rotation = rng.uniform(0.0, 2.0 * np.pi)
    cos_rotation, sin_rotation = np.cos(rotation), np.sin(rotation)
    x = radius_x * radii * np.cos(angles)
    y = radius_y * radii * np.sin(angles)
    rotated_x = x * cos_rotation - y * sin_rotation + center_x
    rotated_y = x * sin_rotation + y * cos_rotation + center_y
    return np.rint(np.column_stack((rotated_x, rotated_y))).astype(np.int32)


def _choose_centers(
    radii: list[float],
    width: int,
    height: int,
    rng: np.random.Generator,
) -> list[tuple[float, float]]:
    margin = max(58.0, max(radii) + 4.0)
    centers: list[tuple[float, float]] = []
    for index, radius in enumerate(radii):
        if index > 0 and index % 4 == 0:
            anchor_x, anchor_y = centers[index - 1]
            angle = rng.uniform(0.0, 2.0 * np.pi)
            distance = (radius + radii[index - 1]) * rng.uniform(0.62, 0.86)
            x = anchor_x + np.cos(angle) * distance
            y = anchor_y + np.sin(angle) * distance
            x = float(np.clip(x, margin, width - margin))
            y = float(np.clip(y, margin, height - margin))
        else:
            x = float(rng.uniform(margin, width - margin))
            y = float(rng.uniform(margin, height - margin))
        centers.append((x, y))
    return centers


def _make_background(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width]
    x_norm = x / max(width - 1, 1)
    y_norm = y / max(height - 1, 1)
    illumination = (
        0.91
        + 0.12 * x_norm
        + 0.055 * y_norm
        + 0.025 * np.sin(x_norm * np.pi * 1.5)
    )
    base = np.asarray((222.0, 219.0, 207.0), dtype=np.float32)
    noise = rng.normal(0.0, 2.3, size=(height, width, 1)).astype(np.float32)
    background = base[None, None, :] * illumination[..., None] + noise
    return np.clip(background, 0, 255).astype(np.uint8)


def _grain_texture(
    rgb: tuple[int, int, int],
    mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    y, x = np.nonzero(mask)
    texture_noise = rng.normal(0.0, 7.0, size=(len(x), 3))
    striation = 5.0 * np.sin((x + y * 0.55) / rng.uniform(5.5, 9.0))
    texture_noise += striation[:, None]
    return np.clip(np.asarray(rgb, dtype=np.float32) + texture_noise, 0, 255).astype(np.uint8)


def _watermark(image_rgb: np.ndarray) -> np.ndarray:
    image = image_rgb.copy()
    height, width = image.shape[:2]
    banner_height = min(42, max(32, height // 10))
    y0 = height - banner_height
    overlay = image.copy()
    cv2.rectangle(overlay, (0, y0), (width, height), (12, 18, 28), thickness=-1)
    cv2.addWeighted(overlay, 0.78, image, 0.22, 0, dst=image)
    cv2.putText(
        image,
        "DEMO - SYNTHETIC",
        (12, height - max(11, banner_height // 3)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return image


def generate_scene(
    seed: int,
    width: int = 640,
    height: int = 480,
    min_grains_per_class: int = 3,
    max_grains_per_class: int = 5,
) -> SyntheticScene:
    """Generate an explicitly synthetic grain scene with visible per-instance masks."""
    if width < 256 or height < 256:
        raise ValueError("Synthetic scenes must be at least 256 by 256 pixels.")
    if min_grains_per_class < 1 or max_grains_per_class < min_grains_per_class:
        raise ValueError("Grain-count limits must satisfy 1 <= min <= max.")

    rng = np.random.default_rng(seed)
    class_ids = np.concatenate(
        [
            np.full(
                int(rng.integers(min_grains_per_class, max_grains_per_class + 1)),
                class_id,
                dtype=np.int32,
            )
            for class_id in range(len(GRAIN_CLASSES))
        ]
    )
    rng.shuffle(class_ids)

    radii = [
        float(
            np.clip(
                rng.normal(GRAIN_CLASSES[int(class_id)].radius_mean, GRAIN_CLASSES[int(class_id)].radius_std),
                13.0,
                53.0,
            )
        )
        for class_id in class_ids
    ]
    centers = _choose_centers(radii, width, height, rng)

    raw_masks: list[np.ndarray] = []
    polygons: list[np.ndarray] = []
    for (center_x, center_y), radius in zip(centers, radii):
        polygon = _polygon(
            center_x,
            center_y,
            radius_x=radius * float(rng.uniform(0.82, 1.18)),
            radius_y=radius * float(rng.uniform(0.72, 1.12)),
            rng=rng,
        )
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], color=1)
        raw_masks.append(mask.astype(bool))
        polygons.append(polygon)

    overlap_pairs = sum(
        bool(np.any(raw_masks[left] & raw_masks[right]))
        for left in range(len(raw_masks))
        for right in range(left + 1, len(raw_masks))
    )

    owner = np.full((height, width), -1, dtype=np.int32)
    for index, mask in enumerate(raw_masks):
        owner[mask] = index

    visible_indices = [index for index in range(len(raw_masks)) if np.any(owner == index)]
    instance_masks = np.stack([owner == index for index in visible_indices], axis=0)
    visible_class_ids = class_ids[visible_indices]

    image_rgb = _make_background(width, height, rng)
    for index, class_id in zip(visible_indices, visible_class_ids):
        visible_mask = owner == index
        image_rgb[visible_mask] = _grain_texture(
            GRAIN_CLASSES[int(class_id)].rgb,
            visible_mask,
            rng,
        )
        cv2.polylines(
            image_rgb,
            [polygons[index]],
            isClosed=True,
            color=tuple(max(0, channel - 24) for channel in GRAIN_CLASSES[int(class_id)].rgb),
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    image_rgb = cv2.convertScaleAbs(image_rgb, alpha=1.0, beta=0)
    image_rgb = cv2.GaussianBlur(image_rgb, (3, 3), sigmaX=0.55)
    image_rgb = _watermark(image_rgb)

    total_frame_pixels = width * height
    total_grain_pixels = int(instance_masks.any(axis=0).sum())
    ground_truth_table: list[dict[str, float | int | str]] = []
    composition_percent: dict[str, float] = {}
    for class_id, spec in enumerate(GRAIN_CLASSES):
        class_instance_indices = np.flatnonzero(visible_class_ids == class_id)
        class_mask = (
            instance_masks[class_instance_indices].any(axis=0)
            if len(class_instance_indices)
            else np.zeros((height, width), dtype=bool)
        )
        area_pixels = int(class_mask.sum())
        composition = (
            area_pixels / total_grain_pixels * 100.0 if total_grain_pixels else 0.0
        )
        composition_percent[spec.name] = composition
        ground_truth_table.append(
            {
                "class": spec.name,
                "count": int(len(class_instance_indices)),
                "area_fraction": area_pixels / total_frame_pixels,
                "composition_percent": composition,
                "area_pixels": area_pixels,
            }
        )

    return SyntheticScene(
        image_rgb=image_rgb,
        instance_masks=instance_masks,
        instance_class_ids=visible_class_ids.astype(np.int32),
        ground_truth_table=ground_truth_table,
        composition_percent=composition_percent,
        overlap_pairs=overlap_pairs,
        seed=seed,
    )
