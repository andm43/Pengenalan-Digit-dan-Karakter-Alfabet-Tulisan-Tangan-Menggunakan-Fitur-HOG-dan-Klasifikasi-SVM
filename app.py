import streamlit as st
import numpy as np
import joblib
import cv2
from PIL import Image
import tempfile
import pandas as pd

from src.preprocess import preprocess_img
from src.features import extract_features

# =========================
# LOAD MODEL
# =========================
model = joblib.load("models/svm_hog_model.joblib")
scaler = joblib.load("models/scaler.joblib")

st.set_page_config(
    page_title="Handwriting Recognition",
    layout="wide"
)

st.title("✍️ Handwriting Recognition Dashboard")
st.caption("Pengenalan Digit & Huruf Tulisan Tangan menggunakan HOG + SVM")

# =========================
# HISTORY
# =========================
if "history" not in st.session_state:
    st.session_state.history = []

# =========================
# PREDICT FUNCTION
# =========================
def predict_from_image(image):
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    image.save(temp.name)

    img = preprocess_img(temp.name)
    feat = extract_features(img).reshape(1, -1)
    feat = scaler.transform(feat)

    pred = model.predict(feat)[0]
    conf = model.predict_proba(feat).max() * 100

    st.session_state.history.append(pred)
    return pred, conf, img

# =========================
# SIDEBAR MENU
# =========================
menu = st.sidebar.radio(
    "Menu",
    ["Upload Image", "Live Webcam", "Statistics"]
)

# =========================
# UPLOAD IMAGE
# =========================
if menu == "Upload Image":

    st.subheader("📤 Upload Image")
    uploaded = st.file_uploader("Upload citra tulisan tangan", type=["png","jpg","jpeg"])

    if uploaded:
        image = Image.open(uploaded)

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Input Image", width=260)

        pred, conf, processed = predict_from_image(image)

        with col2:
            st.image(processed, caption="Preprocessing", clamp=True, width=220)

        st.success(f"Prediction : {pred}")
        st.info(f"Confidence : {conf:.2f}%")

# =========================
# LIVE WEBCAM (TANPA SMOOTHING)
# =========================
elif menu == "Live Webcam":

    st.subheader("📷 Live Webcam (Demo)")
    st.caption("Mode ini hanya untuk demonstrasi. Evaluasi dilakukan pada citra statis.")

    start = st.checkbox("Start Webcam", key="webcam_simple")
    frame_window = st.image([])

    cap = cv2.VideoCapture(0)

    BOX_SIZE = 220

    while start:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        cx, cy = w//2, h//2
        x1 = cx - BOX_SIZE//2
        y1 = cy - BOX_SIZE//2
        x2 = cx + BOX_SIZE//2
        y2 = cy + BOX_SIZE//2

        roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        temp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
        cv2.imwrite(temp.name, gray)

        img = preprocess_img(temp.name)
        feat = extract_features(img).reshape(1, -1)
        feat = scaler.transform(feat)

        pred = model.predict(feat)[0]
        conf = model.predict_proba(feat).max() * 100

        # Draw fixed ROI
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

        label = f"{pred} ({conf:.2f}%)"
        cv2.putText(
            frame,
            label,
            (x1, y1-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0,255,0),
            2
        )

        frame_window.image(frame, channels="BGR")

    cap.release()

# =========================
# STATISTICS
# =========================
elif menu == "Statistics":

    st.subheader("📊 Prediction Statistics")

    if len(st.session_state.history) == 0:
        st.warning("Belum ada data prediksi")
    else:
        df = pd.DataFrame(st.session_state.history, columns=["Prediction"])
        st.dataframe(df)
        st.bar_chart(df["Prediction"].value_counts())
