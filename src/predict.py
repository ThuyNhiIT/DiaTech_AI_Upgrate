import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "diabetes_model.joblib"

FEATURES = [
    "Pregnancies","Glucose","BloodPressure","SkinThickness",
    "Insulin","BMI","DiabetesPedigreeFunction","Age"
]

# Load model
model = joblib.load(MODEL_PATH)

# Ví dụ bệnh nhân mới
patient = {
    "Pregnancies": 6,
    "Glucose": 168,
    "BloodPressure": 72,
    "SkinThickness": 35,
    "Insulin": 0,
    "BMI": 33.6,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 50
}

X_new = pd.DataFrame([patient], columns=FEATURES)
proba = model.predict_proba(X_new)[:, 1][0]
print(f"Xác suất mắc tiểu đường: {proba*100:.2f}%")
