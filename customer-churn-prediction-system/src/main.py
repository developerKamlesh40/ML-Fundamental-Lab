
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field

# Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load trained model
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
model = joblib.load(MODEL_PATH)

# Initialize FastAPI
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict whether a customer may churn.",
    version="1.0.0"
)


# Define input data structure
class Customer(BaseModel):
    Age: int = Field(ge=18, le=100)
    Tenure: int = Field(ge=1, le=120)
    MonthlyCharges: float = Field(gt=0)
    SupportCalls: int = Field(ge=0)
    Contract: str
    InternetService: str


# Health-check endpoint
@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running!"
    }


# Prediction endpoint
@app.post("/predict")
def predict_churn(customer: Customer):

    customer_data = pd.DataFrame([customer.model_dump()])

    prediction = int(model.predict(customer_data)[0])

    probability = float(
        model.predict_proba(customer_data)[0][1]
    )

    return {
        "prediction": prediction,
        "status": "Churn" if prediction == 1 else "Stay",
        "churn_probability": round(probability, 4)
    }
