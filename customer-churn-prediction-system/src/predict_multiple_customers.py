
from pathlib import Path
import joblib
import pandas as pd

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load trained model
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"

model = joblib.load(MODEL_PATH)

# Multiple customer records
customers = pd.DataFrame([
    {
        "Age": 35,
        "Tenure": 6,
        "MonthlyCharges": 1500,
        "SupportCalls": 7,
        "Contract": "Monthly",
        "InternetService": "Fiber"
    },
    {
        "Age": 45,
        "Tenure": 60,
        "MonthlyCharges": 500,
        "SupportCalls": 1,
        "Contract": "Yearly",
        "InternetService": "DSL"
    },
    {
        "Age": 28,
        "Tenure": 3,
        "MonthlyCharges": 1800,
        "SupportCalls": 9,
        "Contract": "Monthly",
        "InternetService": "Fiber"
    }
])

# Generate predictions
predictions = model.predict(customers)

# Get churn probabilities
probabilities = model.predict_proba(customers)[:, 1]

# Add results to customer data
customers["Churn_Prediction"] = predictions
customers["Churn_Probability"] = probabilities.round(3)

customers["Status"] = customers["Churn_Prediction"].map({
    0: "Stay",
    1: "Churn"
})

# Display results
print("\nCustomer Churn Prediction Results")
print("=" * 45)

print(customers.to_string(index=False))
