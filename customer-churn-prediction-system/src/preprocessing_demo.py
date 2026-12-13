
from pathlib import Path
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(PROJECT_ROOT / "data" / "customer_churn.csv")

# Separate input features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Identify numerical and categorical columns
numerical_features = [
    "Age",
    "Tenure",
    "MonthlyCharges",
    "SupportCalls"
]

categorical_features = [
    "Contract",
    "InternetService"
]

# Create numerical preprocessing
numerical_transformer = StandardScaler()

# Create categorical preprocessing
categorical_transformer = OneHotEncoder(
    handle_unknown="ignore"
)

# Combine both transformers
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Fit and transform input data
X_processed = preprocessor.fit_transform(X)

print("Original shape:", X.shape)
print("Processed shape:", X_processed.shape)

print("\nProcessed data:")
print(X_processed[:5])

print("\nEncoded feature names:")
print(preprocessor.get_feature_names_out())