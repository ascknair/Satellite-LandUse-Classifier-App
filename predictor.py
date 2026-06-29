# ============================================================
# Predictor Module
# Satellite Land-Use Classification
# ============================================================

import numpy as np
import tensorflow as tf
from PIL import Image

from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input as mobilenet_preprocess
)

from tensorflow.keras.applications.efficientnet import (
    preprocess_input as efficientnet_preprocess
)

from labels import CLASS_NAMES, MODEL_INFO


# ============================================================
# Load Models
# ============================================================

print("Loading models...")

MODELS = {}

for model_name, info in MODEL_INFO.items():

    if model_name == "MobileNetV2":

        model = tf.keras.models.load_model(
            info["path"],
            custom_objects={
                "preprocess_input": mobilenet_preprocess
            },
            compile=False,
            safe_mode=False
        )

    elif model_name == "EfficientNetB0":

        model = tf.keras.models.load_model(
            info["path"],
            custom_objects={
                "preprocess_input": efficientnet_preprocess
            },
            compile=False,
            safe_mode=False
        )

    else:

        model = tf.keras.models.load_model(
            info["path"],
            compile=False
        )

    MODELS[model_name] = model

    print(f"Loaded: {model_name}")

print("All models loaded.")

# ============================================================
# Image Preprocessing
# ============================================================

IMAGE_SIZE = (64, 64)


def preprocess_image(image):

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    image = image.convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image = np.array(image).astype(np.float32)

    image = image / 255.0

    image = np.expand_dims(image, axis=0)

    return image

# ============================================================
# Prediction
# ============================================================

def predict_image(image, model_name):

    model = MODELS[model_name]

    image = preprocess_image(image)

    probabilities = model.predict(
        image,
        verbose=0
    )[0]

    predicted_index = np.argmax(probabilities)

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(probabilities[predicted_index]) * 100

    top3_indices = np.argsort(probabilities)[::-1][:3]

    top3 = []

    for idx in top3_indices:

        top3.append({

            "class": CLASS_NAMES[idx],

            "confidence": round(
                float(probabilities[idx]) * 100,
                2
            )

        })

    return {

        "prediction": predicted_class,

        "confidence": round(confidence,2),

        "top3": top3,

        "accuracy": MODEL_INFO[model_name]["accuracy"],

        "parameters": MODEL_INFO[model_name]["parameters"],

        "inference": MODEL_INFO[model_name]["inference"]

    }