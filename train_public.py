from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA_CONFIG = ROOT / "public_data.yaml"
RUN_DIRECTORY = ROOT / "runs" / "public_instances"
MODEL_OUTPUT = ROOT / "models" / "public_instances.onnx"
IMAGE_SIZE = 256
EPOCHS = 5
DEVICE = 0 if torch.cuda.is_available() else "cpu"
TRAIN_FRACTION = 1.0 if torch.cuda.is_available() else 0.2


class CalibrationImages(CalibrationDataReader):
    def __init__(self, images: list[Path]):
        self.images = images
        self.index = 0

    def get_next(self):
        if self.index >= len(self.images):
            return None
        image = cv2.imread(str(self.images[self.index]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read calibration image: {self.images[self.index].name}")
        self.index += 1
        height, width = image.shape[:2]
        scale = min(IMAGE_SIZE / width, IMAGE_SIZE / height)
        resized = cv2.resize(
            image,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_LINEAR,
        )
        canvas = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 114, dtype=np.uint8)
        top = (IMAGE_SIZE - resized.shape[0]) // 2
        left = (IMAGE_SIZE - resized.shape[1]) // 2
        canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
        tensor = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
        return {"images": np.ascontiguousarray(tensor, dtype=np.float32) / 255.0}

    def rewind(self):
        self.index = 0


def _export_compact_model(best_model: YOLO) -> None:
    exported = Path(best_model.export(format="onnx", imgsz=IMAGE_SIZE, dynamic=False))
    calibration_images = sorted((ROOT / "data" / "public_instances" / "images" / "train").glob("*.png"))[:64]
    if not calibration_images:
        raise FileNotFoundError("No training images are available for model calibration.")

    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        str(exported),
        str(MODEL_OUTPUT),
        CalibrationImages(calibration_images),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=True,
        op_types_to_quantize=["Conv"],
    )
    compact_model = onnx.load(str(MODEL_OUTPUT))
    allowed_metadata = {"stride", "task", "batch", "imgsz", "names"}
    retained_metadata = [entry for entry in compact_model.metadata_props if entry.key in allowed_metadata]
    del compact_model.metadata_props[:]
    compact_model.metadata_props.extend(retained_metadata)
    compact_model.doc_string = ""
    onnx.checker.check_model(compact_model)
    onnx.save(compact_model, str(MODEL_OUTPUT))


def train() -> dict[str, float]:
    if not DATA_CONFIG.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {DATA_CONFIG}")
    if not (ROOT / "data" / "public_instances" / "images" / "train").is_dir():
        raise FileNotFoundError("Run prepare_public_data.py before starting training.")
    model = YOLO("yolov8x-seg.pt")
    model.train(
        data=str(DATA_CONFIG),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=1,
        device=DEVICE,
        amp=True,
        workers=0,
        fraction=TRAIN_FRACTION,
        seed=42,
        deterministic=True,
        project=str(ROOT / "runs"),
        name="public_instances",
        exist_ok=True,
        plots=False,
        verbose=True,
    )

    best_weights = RUN_DIRECTORY / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Training completed without best weights at {best_weights}")

    best_model = YOLO(str(best_weights))
    _export_compact_model(best_model)
    shipped_model = YOLO(str(MODEL_OUTPUT), task="segment")
    validation = shipped_model.val(
        data=str(DATA_CONFIG),
        imgsz=IMAGE_SIZE,
        batch=1,
        device="cpu",
        plots=False,
        verbose=False,
    )
    metrics = {
        "segmentation_map50": float(validation.seg.map50),
        "segmentation_map50_95": float(validation.seg.map),
    }
    (ROOT / "public_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


if __name__ == "__main__":
    result = train()
    print(json.dumps(result, indent=2))
