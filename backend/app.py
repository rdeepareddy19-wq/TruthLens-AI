from flask import Flask, request, jsonify
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image, UnidentifiedImageError
import torch
import os

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

MODEL_NAME = "delpot/steganograph-ia-detector"

FRONTEND_ORIGIN = os.environ.get("FRONTEND_ORIGIN", "*")

processor = None
model = None


def load_model():
    global processor, model

    if processor is None or model is None:
        print("Loading TruthLens AI Model...")

        processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

        model = AutoModelForImageClassification.from_pretrained(
            MODEL_NAME
        )

        model.eval()

        print("TruthLens AI Model Loaded Successfully!")


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = FRONTEND_ORIGIN
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"

    return response


@app.route("/")
def home():
    return jsonify({
        "message": "TruthLens AI Backend is running"
    })


@app.route("/analyze", methods=["POST"])
def analyze():

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload an image"
        }), 400

    file = request.files["image"]

    if not file.filename:
        return jsonify({
            "error": "No image selected"
        }), 400

    try:
        load_model()

        image = Image.open(file.stream).convert("RGB")

        inputs = processor(
            image,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

        index = probabilities.argmax().item()

        confidence = probabilities[index].item() * 100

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

        return jsonify({
            "result": category,
            "model_label": str(label),
            "confidence": round(confidence, 2),
            "message": "This is an AI model prediction, not a guarantee."
        })

    except (UnidentifiedImageError, OSError):
        return jsonify({
            "error": "Invalid image file"
        }), 400

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


# =====================================
# VIDEO AI DETECTION API
# =====================================

@app.route("/analyze-video", methods=["POST"])
def analyze_video():

    files = request.files.getlist("frames")

    if not files:
        return jsonify({
            "error": "Please upload video frames"
        }), 400

    if len(files) > 8:
        return jsonify({
            "error": "Maximum 8 frames allowed"
        }), 400

    try:
        load_model()

        frame_probabilities = []

        for file in files:

            if not file.filename:
                continue

            image = Image.open(file.stream).convert("RGB")

            inputs = processor(
                image,
                return_tensors="pt"
            )

            with torch.no_grad():
                outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )[0]

            frame_probabilities.append(probabilities)

        if not frame_probabilities:
            return jsonify({
                "error": "No valid video frames found"
            }), 400

        average_probabilities = torch.stack(
            frame_probabilities
        ).mean(dim=0)

        index = average_probabilities.argmax().item()

        confidence = (
            average_probabilities[index].item() * 100
        )

        label = model.config.id2label[index]

        normalized = (
            str(label)
            .lower()
            .replace("_", " ")
            .replace("-", " ")
        )

        if "real" in normalized or "authentic" in normalized:
            category = "Real Video Likely"

        elif any(word in normalized for word in [
            "ai", "fake", "generated", "synthetic"
        ]):
            category = "AI-Generated Video Likely"

        else:
            category = "Model Prediction: " + str(label)

        if confidence < 65:
            category = "Uncertain"

        return jsonify({
            "result": category,
            "model_label": str(label),
            "confidence": round(confidence, 2),
            "frames_analyzed": len(frame_probabilities),
            "message": (
                "This result is based on sampled video frames. "
                "It is an AI prediction, not proof of authenticity."
            )
        })

    except (UnidentifiedImageError, OSError):
        return jsonify({
            "error": "Invalid video frame"
        }), 400

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(debug=False, port=5000)