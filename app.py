# ==============================================================================
# 🚀 Bird Classification Backend (9 Classes, DenseNet121)
# Author: Mugil M
# ==============================================================================

import os
# 🧱 Disable oneDNN logs (optional; hides floating-point warnings)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer

# ==============================================================================
# 🧭 SECTION 1: FLASK APP & CONFIGURATION
# ==============================================================================

app = Flask(__name__)
CORS(app)  # Enable frontend access

# --- Configuration ---
MODEL_PATH = "final_classifier_model_advanced.h5"  # ✅ Full saved model
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.75
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

# ✅ Must match training order exactly
CLASS_NAMES = [
    "CROW",
    "FLAMINGO",
    "HEN",
    "KINGFISHER",
    "OSTRICH",
    "PARROT",
    "PEACOCK",
    "PENGUIN",
    "PIGEON"
]

# ==============================================================================
# 🧠 SECTION 2: LOAD MODEL (Fix for 'Cast' Layer)
# ==============================================================================

# ✅ Proper custom layer for 'Cast'
class CastLayer(Layer):
    """Custom Cast layer to handle mixed precision models"""
    def __init__(self, **kwargs):
        super(CastLayer, self).__init__(**kwargs)

    def call(self, inputs):
        return tf.cast(inputs, tf.float32)

try:
    model = load_model(
        MODEL_PATH,
        compile=False,
        custom_objects={"Cast": CastLayer}  # ✅ Register class, not function
    )
    print(f"✅ Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"❌ FATAL: Error loading model: {e}")
    model = None

# ==============================================================================
# 🧩 SECTION 3: HELPER FUNCTIONS
# ==============================================================================

def allowed_file(filename: str) -> bool:
    """Check if uploaded file is a valid image type"""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_path: str):
    """Load and preprocess image for DenseNet121"""
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=IMG_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return tf.keras.applications.densenet.preprocess_input(img_array)


def predict_from_path(image_path: str):
    """Run inference and return index + confidence"""
    if model is None:
        raise RuntimeError("Model not loaded. Cannot perform prediction.")

    img_array = preprocess_image(image_path)
    preds = model.predict(img_array)
    idx = int(np.argmax(preds))
    confidence = float(np.max(preds))
    return idx, confidence

# ==============================================================================
# 🚀 SECTION 4: PREDICTION ENDPOINT
# ==============================================================================

@app.route("/predict", methods=["POST"])
def predict():
    """POST endpoint for image prediction"""
    if "image" not in request.files:
        return jsonify({"error": "No image file found in request"}), 400

    file = request.files["image"]

    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid or no file selected"}), 400

    filepath = None
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        # Predict
        idx, confidence = predict_from_path(filepath)
        confidence_pct = f"{confidence * 100:.2f}%"

        # Apply confidence threshold
        if confidence < CONFIDENCE_THRESHOLD:
            result = {
                "prediction": "Unknown or Not in Dataset",
                "confidence": confidence_pct,
                "status": "Uncertain"
            }
        else:
            label = CLASS_NAMES[idx]
            result = {
                "prediction": label.replace("_", " ").title(),
                "confidence": confidence_pct,
                "status": "Success"
            }

        return jsonify(result)

    except Exception as e:
        print(f"⚠️ Prediction Error: {e}")
        return jsonify({"error": f"An error occurred: {str(e)}"}), 500

    finally:
        # 🧹 Always delete temp file
        if filepath and os.path.exists(filepath):
            os.remove(filepath)

# ==============================================================================
# 🏁 SECTION 5: RUN SERVER
# ==============================================================================

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
