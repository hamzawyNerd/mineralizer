from __future__ import annotations

import io
import os
import secrets
import threading
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory, session
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "public_instances.onnx"
UPLOAD_DIR = ROOT / "uploads"
SAMPLES_DIR = ROOT / "samples"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_POLYGONS = 1000
MAX_POINTS_PER_POLYGON = 1000

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

_model: YOLO | None = None
_model_lock = threading.Lock()
_analyses: dict[str, dict[str, Any]] = {}
_analysis_lock = threading.Lock()


def get_model() -> YOLO:
    global _model
    with _model_lock:
        if _model is None:
            if not MODEL_PATH.is_file():
                raise FileNotFoundError(f"Public instance model not found: {MODEL_PATH}")
            _model = YOLO(str(MODEL_PATH), task="segment")
        return _model


def _sample_names() -> list[str]:
    return sorted(path.name for path in SAMPLES_DIR.glob("public_demo_*.jpg"))


def _clean_polygons(polygons: Any, width: int, height: int) -> list[dict[str, Any]]:
    if not isinstance(polygons, list) or len(polygons) > MAX_POLYGONS:
        raise ValueError("Polygons must be a list with no more than 1000 entries.")

    cleaned = []
    for polygon in polygons:
        if not isinstance(polygon, dict):
            raise ValueError("Each polygon must be an object.")
        points = polygon.get("points")
        if not isinstance(points, list) or not 3 <= len(points) <= MAX_POINTS_PER_POLYGON:
            raise ValueError("Each polygon must contain between 3 and 1000 points.")

        clean_points = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("Each point must contain an x and y coordinate.")
            x, y = float(point[0]), float(point[1])
            if not np.isfinite(x) or not np.isfinite(y):
                raise ValueError("Polygon coordinates must be finite numbers.")
            clean_points.append([min(max(x, 0.0), float(width)), min(max(y, 0.0), float(height))])

        confidence = polygon.get("confidence")
        if confidence is not None:
            confidence = float(confidence)
            if not np.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError("Confidence must be between 0 and 1.")

        cleaned.append(
            {
                "id": str(polygon.get("id") or uuid.uuid4().hex),
                "points": clean_points,
                "confidence": confidence,
            }
        )
    return cleaned


def _run_inference(image_path: Path) -> tuple[int, int, list[dict[str, Any]]]:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        width, height = image.size
    results = get_model().predict(str(image_path), conf=0.25, imgsz=320, verbose=False)
    if not results:
        raise RuntimeError("The model returned no inference result.")

    result = results[0]
    masks = result.masks
    boxes = result.boxes
    if masks is None or boxes is None:
        return width, height, []

    polygons = []
    confidences = boxes.conf.cpu().numpy().tolist()
    for index, raw_points in enumerate(masks.xy):
        points = np.asarray(raw_points, dtype=np.float32)
        if len(points) < 3:
            continue
        contour = points.reshape((-1, 1, 2))
        simplified = cv2.approxPolyDP(contour, 1.5, True).reshape((-1, 2))
        if len(simplified) < 3:
            continue
        polygons.append(
            {
                "id": uuid.uuid4().hex,
                "points": simplified.astype(float).tolist(),
                "confidence": float(confidences[index]) if index < len(confidences) else None,
            }
        )
    return width, height, polygons


@app.get("/")
def index():
    return render_template("index.html", public_samples=_sample_names())


@app.get("/samples/<path:filename>")
def public_sample(filename: str):
    if filename not in _sample_names():
        return "Sample not found.", 404
    return send_from_directory(SAMPLES_DIR, filename)


@app.get("/uploads/<path:filename>")
def uploaded_image(filename: str):
    return send_from_directory(UPLOAD_DIR, filename)


@app.post("/api/analyze")
def analyze():
    upload = request.files.get("image")
    sample_name = request.form.get("sample")
    if upload is None and not sample_name:
        return jsonify(error="Choose an image or a public demo image."), 400

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid.uuid4().hex}.jpg"
    stored_path = UPLOAD_DIR / stored_name
    display_name = "public demo image"

    try:
        if sample_name:
            if sample_name not in _sample_names():
                return jsonify(error="Unknown public demo image."), 400
            source_path = SAMPLES_DIR / sample_name
            display_name = sample_name
            with Image.open(source_path) as source:
                source.convert("RGB").save(stored_path, format="JPEG", quality=95)
        else:
            if not upload or not secure_filename(upload.filename or ""):
                return jsonify(error="The uploaded file must have a valid filename."), 400
            display_name = secure_filename(upload.filename or "uploaded image")
            try:
                with Image.open(upload.stream) as source:
                    source.convert("RGB").save(stored_path, format="JPEG", quality=95)
            except (UnidentifiedImageError, OSError):
                return jsonify(error="The uploaded file is not a readable image."), 400

        width, height, polygons = _run_inference(stored_path)
    except FileNotFoundError as error:
        stored_path.unlink(missing_ok=True)
        return jsonify(error=str(error)), 503
    except (RuntimeError, ValueError, OSError) as error:
        stored_path.unlink(missing_ok=True)
        app.logger.exception("Instance inference failed")
        return jsonify(error=f"Instance inference failed: {error}"), 500

    analysis_id = uuid.uuid4().hex
    analysis = {
        "id": analysis_id,
        "filename": display_name,
        "stored_name": stored_name,
        "width": width,
        "height": height,
        "polygons": polygons,
    }
    with _analysis_lock:
        _analyses[analysis_id] = analysis
    session["analysis_id"] = analysis_id
    return jsonify(_public_analysis(analysis))


def _public_analysis(analysis: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": analysis["id"],
        "filename": analysis["filename"],
        "image_url": f"/uploads/{analysis['stored_name']}",
        "width": analysis["width"],
        "height": analysis["height"],
        "polygons": analysis["polygons"],
        "instance_count": len(analysis["polygons"]),
    }


@app.get("/api/analysis")
def current_analysis():
    analysis_id = session.get("analysis_id")
    with _analysis_lock:
        analysis = _analyses.get(analysis_id)
    return jsonify(_public_analysis(analysis) if analysis else {})


@app.post("/api/polygons")
def update_polygons():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or payload.get("analysis_id") != session.get("analysis_id"):
        return jsonify(error="No active analysis was found."), 400

    with _analysis_lock:
        analysis = _analyses.get(payload["analysis_id"])
        if analysis is None:
            return jsonify(error="The active analysis has expired."), 404
        try:
            polygons = _clean_polygons(payload.get("polygons"), analysis["width"], analysis["height"])
        except (TypeError, ValueError, OverflowError) as error:
            return jsonify(error=str(error)), 400
        analysis["polygons"] = polygons
        response = _public_analysis(analysis)
    return jsonify(response)


@app.post("/export.xlsx")
def export_excel():
    analysis_id = session.get("analysis_id")
    with _analysis_lock:
        analysis = _analyses.get(analysis_id)
    if analysis is None:
        return jsonify(error="Analyze an image before exporting results."), 400

    rows = [
        {
            "image": analysis["filename"],
            "instance_count": len(analysis["polygons"]),
            "instance_index": index,
            "confidence": polygon["confidence"],
        }
        for index, polygon in enumerate(analysis["polygons"], start=1)
    ]
    if not rows:
        rows = [{"image": analysis["filename"], "instance_count": 0, "instance_index": None, "confidence": None}]
    output = io.BytesIO()
    pd.DataFrame(rows).to_excel(output, index=False, sheet_name="Instances")
    output.seek(0)
    return send_file(
        output,
        as_attachment=True,
        download_name="instance_results.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.post("/api/clear")
def clear_analysis():
    analysis_id = session.pop("analysis_id", None)
    if analysis_id:
        with _analysis_lock:
            analysis = _analyses.pop(analysis_id, None)
        if analysis:
            (UPLOAD_DIR / analysis["stored_name"]).unlink(missing_ok=True)
    return jsonify(status="cleared")


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify(error="Image exceeds the 20 MiB upload limit."), 413


if __name__ == "__main__":
    app.run(debug=False)
