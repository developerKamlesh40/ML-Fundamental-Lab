
from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
INPUT_PATH = PROJECT_ROOT / "data" / "new_customers.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "churn_predictions.csv"

# Load trained model
model = joblib.load(MODEL_PATH)

# Load new customer data
customers = pd.read_csv(INPUT_PATH)

# Predict churn
predictions = model.predict(customers)

# Calculate churn probabilities
probabilities = model.predict_proba(customers)[:, 1]

# Add predictions
customers["Churn_Prediction"] = predictions
customers["Churn_Probability"] = probabilities.round(3)

customers["Status"] = customers["Churn_Prediction"].map({
    0: "Stay",
    1: "Churn"
})

# Save predictions
customers.to_csv(OUTPUT_PATH, index=False)

print("Prediction completed!")
print("\nResults:")
print(customers.to_string(index=False))

print("\nSaved output to:", OUTPUT_PATH)
