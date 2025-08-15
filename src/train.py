import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

# Đường dẫn
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "diabetes.csv"
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "diabetes_model.joblib"

# Cột dữ liệu
FEATURES = [
    "Pregnancies","Glucose","BloodPressure","SkinThickness",
    "Insulin","BMI","DiabetesPedigreeFunction","Age"
]
TARGET = "Outcome"

# Cột có giá trị 0 không hợp lý
ZERO_AS_NA = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]

# Load dữ liệu
df = pd.read_csv(DATA_PATH)
for col in ZERO_AS_NA:
    df[col] = df[col].replace(0, np.nan)

X = df[FEATURES]
y = df[TARGET]

# Tách train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Tiền xử lý
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
preprocessor = ColumnTransformer(
    transformers=[("num", numeric_transformer, FEATURES)]
)

# Logistic Regression
clf = LogisticRegression(
    solver="liblinear", class_weight="balanced", random_state=42
)

# Pipeline
pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("clf", clf)
])
pipe.fit(X_train, y_train)

# Hiệu chuẩn xác suất
calibrated_clf = CalibratedClassifierCV(pipe, method="isotonic", cv=5)
calibrated_clf.fit(X_train, y_train)

# Đánh giá
y_proba = calibrated_clf.predict_proba(X_test)[:, 1]
print(f"ROC AUC: {roc_auc_score(y_test, y_proba):.3f}")
print(f"Brier score: {brier_score_loss(y_test, y_proba):.3f}")
print(f"Log loss: {log_loss(y_test, y_proba):.3f}")

# Lưu model
joblib.dump(calibrated_clf, MODEL_PATH)
print(f"✅ Model saved to {MODEL_PATH}")


from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Dự đoán nhãn
y_pred = calibrated_clf.predict(X_test)

# Tính các chỉ số đánh giá
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy: {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall: {rec:.3f}")
print(f"F1-score: {f1:.3f}")

# Ma trận nhầm lẫn
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Không bệnh", "Bệnh"])
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.show()
