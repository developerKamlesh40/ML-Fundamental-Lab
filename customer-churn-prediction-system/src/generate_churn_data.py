
from pathlib import Path

import numpy as np
import pandas as pd

# Reproducible random data
np.random.seed(42)

# Number of customers
n = 500

# Generate customer features
age = np.random.randint(18, 70, n)

tenure = np.random.randint(1, 73, n)

monthly_charges = np.random.randint(300, 2000, n)

support_calls = np.random.randint(0, 10, n)

contract = np.random.choice(
    ["Monthly", "Yearly"],
    n,
    p=[0.7, 0.3]
)

internet_service = np.random.choice(
    ["Fiber", "DSL", "No internet"]
)

# Generate churn probability
churn_score = (
    0.8 * (contract == "Monthly").astype(int)
    + 0.12 * support_calls
    - 0.025 * tenure
    + 0.0005 * monthly_charges
)

# Convert score into probability
churn_probability = 1 / (1 + np.exp(-(
    churn_score - 1.8
)))

# Generate target labels
churn = np.random.binomial(
    1,
    churn_probability
)

# Create DataFrame
df = pd.DataFrame({
    "Age": age,
    "Tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "SupportCalls": support_calls,
    "Contract": contract,
    "InternetService": internet_service,
    "Churn": churn
})

# Save dataset
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "customer_churn.csv"

df.to_csv(DATA_PATH, index=False)

print("Dataset generated successfully!")
print("\nFirst five records:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nChurn distribution:")
print(df["Churn"].value_counts())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

print("\nStatistical summary:")
print(df.describe())
