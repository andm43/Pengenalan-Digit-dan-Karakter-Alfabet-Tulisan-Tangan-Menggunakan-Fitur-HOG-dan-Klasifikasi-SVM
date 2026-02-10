import os
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# LOAD FEATURES
# =========================
data = np.load("dataset/features.npz")
X, y = data["X"], data["y"]

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# =========================
# SCALING
# =========================
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# =========================
# TRAIN MODEL (TANPA GRIDSEARCH)
# =========================
model = SVC(
    C=10,
    gamma="scale",
    kernel="rbf",
    probability=True,
    class_weight="balanced"
)

model.fit(X_train_s, y_train)

# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test_s)

print(classification_report(y_test, y_pred))
print("Accuracy:", model.score(X_test_s, y_test))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10,8))
sns.heatmap(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# =========================
# SAVE MODEL
# =========================
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/svm_hog_model.joblib")
joblib.dump(scaler, "models/scaler.joblib")

print("Model & scaler saved.")
