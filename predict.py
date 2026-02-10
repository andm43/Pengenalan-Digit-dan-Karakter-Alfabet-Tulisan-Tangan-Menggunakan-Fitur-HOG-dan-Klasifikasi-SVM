import argparse
import numpy as np
import joblib
import os

from src.preprocess import preprocess_img
from src.features import extract_features

# Path
ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "svm_hog_model.joblib")
SCALER_PATH = os.path.join(ROOT, "models", "scaler.joblib")

def main(img_path):
    # Load model & scaler
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run train.py first.")

    model = joblib.load(MODEL_PATH)

    scaler = None
    if os.path.exists(SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)

    # Preprocess image
    img = preprocess_img(img_path)
    if img is None:
        raise ValueError("Failed to preprocess image.")

    # Extract feature
    feat = extract_features(img)
    feat = feat.reshape(1, -1)

    if scaler is not None:
        feat = scaler.transform(feat)

    # Prediction
    pred = model.predict(feat)[0]

    # Confidence (if available)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(feat)[0]
        confidence = np.max(proba)
        confidence = f"{confidence:.2f}"
    else:
        confidence = "N/A"

    print(f"Prediction : {pred}")
    print(f"Confidence : {confidence}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Handwriting Character Prediction")
    parser.add_argument("--img", required=True, help="Path to input image")
    args = parser.parse_args()

    main(args.img)
