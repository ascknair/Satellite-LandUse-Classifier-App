# ============================================================
# EuroSAT Class Labels
# ============================================================

CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]

# ============================================================
# Model Information
# ============================================================

MODEL_INFO = {
    "Custom CNN": {
        "path": "models/custom_cnn_best.keras",
        "accuracy": "89.70%",
        "parameters": "2,194,122",
        "inference": "78.62 ms/image"
    },

    "MobileNetV2": {
        "path": "models/mobilenetv2_best.keras",
        "accuracy": "86.12%",
        "parameters": "2,588,490",
        "inference": "82.06 ms/image"
    },

    "EfficientNetB0": {
        "path": "models/efficientnetb0_best.keras",
        "accuracy": "92.05%",
        "parameters": "4,380,077",
        "inference": "85.87 ms/image"
    }
}