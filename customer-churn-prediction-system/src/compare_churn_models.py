
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(PROJECT_ROOT / "data" / "customer_churn.csv")

X = df.drop("Churn", axis=1)
y = df["Churn"]

numerical_features = [
    "Age", "Tenure", "MonthlyCharges", "SupportCalls"
]

categorical_features = [
    "Contract", "InternetService"
]

# Split data once, for a fair comparison
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

def create_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

# Define algorithms
# models = {
#     "Logistic Regression": LogisticRegression(max_iter=1000),

#     "Random Forest": RandomForestClassifier(
#         n_estimators=200,
#         random_state=42
#     )
# }

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Logistic Regression Balanced": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "Random Forest Balanced": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}

# Train and evaluate
for name, classifier in models.items():

    model = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("classifier", classifier)
        ]
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, zero_division=0))
    print("Recall:", recall_score(y_test, y_pred, zero_division=0))
    print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))