
import os
import io
import base64
import tempfile
import traceback

from pathlib import Path

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_from_directory,
)

from PIL import Image, UnidentifiedImageError
from gradio_client import Client, handle_file


# =========================================================
# CONFIGURATION
# =========================================================

SPACE_ID = "PravinPatil007/pcb-defect-detection-api"

HF_TOKEN = os.getenv("HF_TOKEN")

MAX_UPLOAD_SIZE = 12 * 1024 * 1024  # 12 MB

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "webp",
}

AVAILABLE_MODELS = [
    "YOLO11s",
    "YOLO11m",
    "FasterRCNN",
    "Fusion",
]

app = Flask(
    __name__,
    template_folder=".",
    static_folder=None,
)

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE


# =========================================================
# HUGGING FACE CLIENT
# =========================================================

_client = None


def get_client():
    global _client

    if _client is None:
        print("[PCBVision] Connecting to Hugging Face Space...")

        if HF_TOKEN:
            _client = Client(
                SPACE_ID,
                token=HF_TOKEN,
                verbose=False,
            )
        else:
            _client = Client(
                SPACE_ID,
                verbose=False,
            )

        print("[PCBVision] Connected.")

    return _client


# =========================================================
# FILE VALIDATION
# =========================================================

def allowed_file(filename):
    if "." not in filename:
        return False

    extension = filename.rsplit(".", 1)[1].lower()

    return extension in ALLOWED_EXTENSIONS


def validate_uploaded_image(file):
    if not file or not file.filename:
        raise ValueError("Please select a PCB image.")

    if not allowed_file(file.filename):
        raise ValueError(
            "Unsupported image format. "
            "Upload PNG, JPG, JPEG or WEBP."
        )

    image_bytes = file.read()

    if not image_bytes:
        raise ValueError("The uploaded image is empty.")

    if len(image_bytes) > MAX_UPLOAD_SIZE:
        raise ValueError("Image must be smaller than 12 MB.")

    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.verify()

        image = Image.open(io.BytesIO(image_bytes))
        image = image.convert("RGB")

    except (UnidentifiedImageError, OSError):
        raise ValueError("The uploaded file is not a valid image.")

    width, height = image.size

    if width < 32 or height < 32:
        raise ValueError("Image dimensions must be at least 32x32.")

    if width > 6000 or height > 6000:
        raise ValueError("Image dimensions cannot exceed 6000x6000.")

    return image, image_bytes


# =========================================================
# IMAGE CONVERSION
# =========================================================

def remote_image_to_base64(image_result):
    """
    Converts Gradio's returned image filepath or image object
    into a browser-compatible Base64 data URL.
    """

    if image_result is None:
        return None

    if isinstance(image_result, dict):
        image_result = (
            image_result.get("path")
            or image_result.get("url")
        )

    if isinstance(image_result, Image.Image):
        image = image_result.convert("RGB")

    elif isinstance(image_result, (str, Path)):
        image_path = Path(str(image_result))

        if not image_path.exists():
            raise FileNotFoundError(
                f"Remote annotated image not found: {image_path}"
            )

        image = Image.open(image_path).convert("RGB")

    else:
        raise TypeError(
            f"Unsupported image output: {type(image_result).__name__}"
        )

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=92,
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded}"


# =========================================================
# MODEL CONFIDENCE
# =========================================================

def get_model_statistics(model_result):
    if not isinstance(model_result, dict):
        return {
            "confidence": 0,
            "detections": 0,
            "defects": {},
        }

    if model_result.get("status") != "success":
        return {
            "confidence": 0,
            "detections": 0,
            "defects": {},
        }

    summary = model_result.get("summary", {})

    detections = model_result.get("detections", [])

    confidence = summary.get(
        "average_confidence_percent",
        0,
    )

    try:
        confidence = float(confidence)
    except (ValueError, TypeError):
        confidence = 0

    return {
        "confidence": round(confidence, 2),
        "detections": len(detections),
        "defects": summary.get("defect_counts", {}),
    }


def select_best_model(comparison):
    results = comparison.get("results", {})

    candidates = []

    for model_name in AVAILABLE_MODELS:
        model_result = results.get(model_name, {})

        if model_result.get("status") != "success":
            continue

        stats = get_model_statistics(model_result)

        candidates.append({
            "model": model_name,
            "confidence": stats["confidence"],
            "detections": stats["detections"],
        })

    if not candidates:
        return None

    # Highest average confidence first.
    # Detection count breaks ties.
    candidates.sort(
        key=lambda item: (
            item["confidence"],
            item["detections"],
        ),
        reverse=True,
    )

    return candidates[0]["model"]


# =========================================================
# API ROUTES
# =========================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/style.css")
def stylesheet():
    return send_from_directory(".", "style.css")


@app.route("/app.js")
def javascript():
    return send_from_directory(".", "app.js")


@app.route("/api/health")
def health():
    return jsonify({
        "status": "online",
        "service": "PCBVision AI",
        "models": AVAILABLE_MODELS,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({
            "success": False,
            "error": "No image was uploaded.",
        }), 400

    uploaded_file = request.files["image"]

    try:
        image, image_bytes = validate_uploaded_image(
            uploaded_file
        )

        # Create a temporary image for Gradio.
        with tempfile.NamedTemporaryFile(
            suffix=".png",
            delete=False,
        ) as temp_file:

            temp_path = temp_file.name

            image.save(
                temp_path,
                format="PNG",
            )

        try:
            client = get_client()

            print("[PCBVision] Running all models...")

            # Calls your existing predict_all API.
            api_result = client.predict(
                handle_file(temp_path),
                api_name="/predict_all",
            )

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

        if not isinstance(api_result, (list, tuple)):
            raise RuntimeError(
                "Unexpected response from Hugging Face API."
            )

        if len(api_result) < 5:
            raise RuntimeError(
                "The predict_all API returned an incomplete response."
            )

        # Gradio output order from your app.py:
        # 0 = YOLO11s image
        # 1 = YOLO11m image
        # 2 = FasterRCNN image
        # 3 = Fusion image
        # 4 = comparison JSON

        model_images = {
            "YOLO11s": api_result[0],
            "YOLO11m": api_result[1],
            "FasterRCNN": api_result[2],
            "Fusion": api_result[3],
        }

        comparison = api_result[4]

        if not isinstance(comparison, dict):
            raise RuntimeError(
                "The comparison output is not valid JSON."
            )

        best_model = select_best_model(comparison)

        if best_model is None:
            return jsonify({
                "success": False,
                "error": (
                    "All models failed to produce "
                    "a successful prediction."
                ),
                "comparison": comparison,
            }), 502

        best_result = comparison["results"][best_model]

        best_stats = get_model_statistics(
            best_result
        )

        annotated_image = remote_image_to_base64(
            model_images[best_model]
        )

        # Prepare comparison data for frontend.
        model_comparison = {}

        for model_name in AVAILABLE_MODELS:
            model_result = comparison.get(
                "results", {}
            ).get(model_name, {})

            stats = get_model_statistics(
                model_result
            )

            model_comparison[model_name] = {
                "status": model_result.get(
                    "status",
                    "error",
                ),
                "confidence": stats["confidence"],
                "detections": stats["detections"],
                "defects": stats["defects"],
            }

        return jsonify({
            "success": True,

            "best_model": best_model,

            "best_confidence": best_stats["confidence"],

            "total_defects": best_stats["detections"],

            "defect_counts": best_stats["defects"],

            "annotated_image": annotated_image,

            "detections": best_result.get(
                "detections", []
            ),

            "inference_time_ms": best_result.get(
                "inference_time_ms", 0
            ),

            "comparison_time_ms": comparison.get(
                "total_comparison_time_ms", 0
            ),

            "models": model_comparison,
        })

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error),
        }), 400

    except Exception as error:
        traceback.print_exc()

        return jsonify({
            "success": False,
            "error": (
                "Prediction failed. Check that your "
                "Hugging Face Space is running."
            ),
            "details": str(error),
        }), 500


# =========================================================
# ERROR HANDLERS
# =========================================================

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "success": False,
        "error": "Image exceeds the 12 MB upload limit.",
    }), 413


# =========================================================
# RUN FLASK
# =========================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
    )
