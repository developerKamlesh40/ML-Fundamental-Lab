
from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"

# Load trained model
model = joblib.load(MODEL_PATH)

# New customer data
new_customer = pd.DataFrame([{
    "Age": 35,
    "Tenure": 6,
    "MonthlyCharges": 1500,
    "SupportCalls": 7,
    "Contract": "Monthly",
    "InternetService": "Fiber"
}])

# Predict churn
prediction = model.predict(new_customer)

if prediction[0] == 1:
    print("Prediction: Customer may churn.")
else:
    print("Prediction: Customer may stay.")

# Get churn probability
probability = model.predict_proba(new_customer)[0][1]

print(f"Churn probability: {probability:.2%}")
