import os

# Vercel's filesystem is read-only except /tmp, so Hugging Face must cache the
# model there. This has to be set BEFORE transformers is imported.
os.environ.setdefault("HF_HOME", "/tmp/huggingface")

import logging
from threading import Lock

import torch
from flask import Flask, request, jsonify
from PIL import Image, UnidentifiedImageError
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)

app = Flask(__name__)

# Keep requests below Vercel's default 4.5 MB body limit.
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

MODEL_NAME = "delpot/steganograph-ia-detector"

FRONTEND_ORIGIN = os.environ.get(
    "FRONTEND_ORIGIN", "*"
).rstrip("/")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

processor = None
model = None
model_lock = Lock()


def load_model():
    global processor, model

    if processor is not None and model is not None:
        return

    with model_lock:
        if processor is not None and model is not None:
            return

        logger.info("Loading TruthLens AI model")

        new_processor = AutoImageProcessor.from_pretrained(
            MODEL_NAME,
            use_fast=False
        )

        new_model = AutoModelForImageClassification.from_pretrained(
            MODEL_NAME
        )

        new_model.eval()

        processor = new_processor
        model = new_model

        logger.info("TruthLens AI model loaded")


def predict_image(image):
    load_model()

    image = image.convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    with torch.inference_mode():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )[0]

    index = int(probabilities.argmax().item())

    confidence = float(probabilities[index].item() * 100)

    label = model.config.id2label[index]

    normalized = (
        str(label)
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )

    if "real" in normalized or "authentic" in normalized:
        category = "Real Photo Likely"

    elif any(word in normalized for word in [
        "ai", "fake", "generated", "synthetic"
    ]):
        category = "AI-Generated Likely"

    else:
        category = "Model Prediction: " + str(label)

    if confidence < 65:
        category = "Uncertain"

    return {
        "result": category,
        "model_label": str(label),
        "confidence": round(confidence, 2)
    }


@app.after_request
def add_cors_headers(response):

    response.headers["Access-Control-Allow-Origin"] = (
        FRONTEND_ORIGIN
    )

    response.headers["Access-Control-Allow-Methods"] = (
        "GET, POST, OPTIONS"
    )

    response.headers["Access-Control-Allow-Headers"] = (
        "Content-Type"
    )

    response.headers["Access-Control-Max-Age"] = "86400"

    return response


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Upload too large. Please use an image under 4 MB."
    }), 413


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "TruthLens AI Backend is running"
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None
    })


@app.route("/analyze", methods=["POST", "OPTIONS"])
def analyze():

    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload an image using the image field."
        }), 400

    uploaded_file = request.files["image"]

    if not uploaded_file.filename:
        return jsonify({
            "error": "No image selected."
        }), 400

    try:
        image = Image.open(uploaded_file.stream)
        image.verify()

        uploaded_file.stream.seek(0)

        image = Image.open(uploaded_file.stream).convert("RGB")

        prediction = predict_image(image)

        return jsonify({
            **prediction,
            "message": (
                "AI prediction only. This is not proof "
                "of image authenticity."
            )
        })

    except (UnidentifiedImageError, OSError):
        return jsonify({
            "error": "Invalid or unsupported image file."
        }), 400

    except Exception:
        logger.exception("Image analysis failed")

        return jsonify({
            "error": (
                "AI analysis failed. Check the backend "
                "deployment logs for details."
            )
        }), 500


@app.route("/analyze-video", methods=["POST", "OPTIONS"])
def analyze_video():

    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})

    files = request.files.getlist("frames")

    if not files:
        return jsonify({
            "error": "Please upload video frames."
        }), 400

    if len(files) > 8:
        return jsonify({
            "error": "Maximum 8 frames allowed."
        }), 400

    try:
        predictions = []

        for uploaded_file in files:

            if not uploaded_file.filename:
                continue

            image = Image.open(
                uploaded_file.stream
            ).convert("RGB")

            predictions.append(
                predict_image(image)
            )

        if not predictions:
            return jsonify({
                "error": "No valid video frames found."
            }), 400

        # Average class probabilities would be preferable
        # when available; these are averaged confidence
        # values only for the reported prediction.
        from collections import Counter

        counts = Counter(
            item["model_label"] for item in predictions
        )

        winning_label, _ = counts.most_common(1)[0]

        matching = [
            item for item in predictions
            if item["model_label"] == winning_label
        ]

        confidence = sum(
            item["confidence"] for item in matching
        ) / len(matching)

        category = matching[0]["result"]

        return jsonify({
            "result": category.replace(
                "Photo", "Video"
            ),
            "model_label": winning_label,
            "confidence": round(confidence, 2),
            "frames_analyzed": len(predictions),
            "message": (
                "This is an AI prediction based on sampled "
                "video frames, not proof of authenticity."
            )
        })

    except (UnidentifiedImageError, OSError):
        return jsonify({
            "error": "Invalid video frame."
        }), 400

    except Exception:
        logger.exception("Video analysis failed")

        return jsonify({
            "error": (
                "Video analysis failed. Check backend logs."
            )
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )