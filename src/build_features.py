import os
import numpy as np
from src.preprocess import preprocess_img
from src.features import extract_features

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(ROOT, "dataset", "images")
OUT = os.path.join(ROOT, "dataset", "features.npz")

X, y = [], []

print("Scanning:", IMG_DIR)

for label in sorted(os.listdir(IMG_DIR)):
    label_dir = os.path.join(IMG_DIR, label)
    if not os.path.isdir(label_dir):
        continue

    for fn in sorted(os.listdir(label_dir)):
        if not fn.lower().endswith((".png",".jpg",".jpeg",".bmp",".tif",".tiff")):
            continue

        path = os.path.join(label_dir, fn)
        img = preprocess_img(path)

        if img is None:
            print("Preprocess FAIL:", path)
            continue

        feat = extract_features(img)
        if feat is None or len(feat) == 0:
            print("Feature FAIL:", path)
            continue

        X.append(feat)
        y.append(label)

print("Total samples:", len(X))

if len(X) == 0:
    raise RuntimeError("NO FEATURES EXTRACTED. Check preprocessing or dataset path.")

X = np.vstack(X)
y = np.array(y)

np.savez(OUT, X=X, y=y)
print("Saved:", OUT)
