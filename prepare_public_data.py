from __future__ import annotations

import random
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "source" / "stage1_train.zip"
EXTRACTED = ROOT / "data" / "source" / "stage1_train"
DESTINATION = ROOT / "data" / "public_instances"
SAMPLES = ROOT / "samples"
SPLIT_SEED = 42
VALIDATION_FRACTION = 0.2


def safe_extract(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Archive member escapes extraction directory: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def _polygon_line(mask_path: Path, width: int, height: int) -> str | None:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Could not read annotation mask: {mask_path.name}")
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    contour = cv2.approxPolyDP(contour, max(1.0, perimeter * 0.002), True).reshape((-1, 2))
    if len(contour) < 3 or cv2.contourArea(contour.reshape((-1, 1, 2))) < 2:
        return None
    normalized = []
    for x, y in contour:
        normalized.extend((f"{min(max(float(x) / width, 0.0), 1.0):.6f}", f"{min(max(float(y) / height, 0.0), 1.0):.6f}"))
    return "0 " + " ".join(normalized)


def _prepare_image(image_dir: Path, split: str, image_index: int) -> Path:
    image_path = next(image_dir.glob("*"), None)
    if image_path is None:
        raise ValueError(f"Image directory is empty: {image_dir}")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {image_path.name}")

    image_output = DESTINATION / "images" / split / f"{image_index:04d}.png"
    label_output = DESTINATION / "labels" / split / f"{image_index:04d}.txt"
    image_output.parent.mkdir(parents=True, exist_ok=True)
    label_output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(image_output), image):
        raise OSError(f"Could not write prepared image: {image_output}")

    height, width = image.shape[:2]
    lines = []
    for mask_path in sorted((image_dir.parent / "masks").glob("*.png")):
        line = _polygon_line(mask_path, width, height)
        if line:
            lines.append(line)
    label_output.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return image_output


def _write_public_samples(image_paths: list[Path]) -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    for stale_sample in SAMPLES.glob("public_demo_*.jpg"):
        stale_sample.unlink()
    for index, source_path in enumerate(image_paths[:4], start=1):
        image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read demo image: {source_path.name}")
        height, width = image.shape[:2]
        scale = min(640 / max(width, height), 1.0)
        resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        output_path = SAMPLES / f"public_demo_{index:02d}.jpg"
        if not cv2.imwrite(str(output_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            raise OSError(f"Could not write demo image: {output_path}")


def prepare() -> tuple[int, int]:
    if not ARCHIVE.is_file():
        raise FileNotFoundError(
            f"Place the public training archive at {ARCHIVE.relative_to(ROOT)} before preparing the dataset."
        )
    if not EXTRACTED.exists():
        safe_extract(ARCHIVE, EXTRACTED)

    image_directories = sorted(
        path.parent for path in EXTRACTED.glob("*/images/*") if path.is_file()
    )
    image_directories = sorted(set(image_directories))
    if not image_directories:
        raise FileNotFoundError("No image folders were found in the extracted training archive.")

    random.Random(SPLIT_SEED).shuffle(image_directories)
    validation_count = max(1, round(len(image_directories) * VALIDATION_FRACTION))
    validation_set = set(image_directories[:validation_count])
    train_images = []
    for index, image_directory in enumerate(image_directories):
        split = "val" if image_directory in validation_set else "train"
        prepared_path = _prepare_image(image_directory, split, index)
        if split == "train":
            train_images.append(prepared_path)

    _write_public_samples(train_images)
    config_path = ROOT / "public_data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["path"] = DESTINATION.relative_to(ROOT).as_posix()
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return len(image_directories) - validation_count, validation_count


if __name__ == "__main__":
    train_count, validation_count = prepare()
    print(f"Prepared {train_count} training and {validation_count} validation images.")
