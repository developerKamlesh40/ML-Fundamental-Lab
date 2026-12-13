
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(PROJECT_ROOT / "data" / "spam.csv")

X = df["message"]
y = df["label"]

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Convert text into numerical features
vectorizer = CountVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. Create three ML models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# 5. Train and evaluate each model
for name, model in models.items():

    print(f"\n{'=' * 45}")
    print(name)
    print("=" * 45)

    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    print("Actual labels:    ", list(y_test))
    print("Predicted labels: ", list(y_pred))

    print("Accuracy: ", accuracy_score(y_test, y_pred))
    print(
        "Precision:",
        precision_score(y_test, y_pred, pos_label="spam", zero_division=0)
    )
    print(
        "Recall:   ",
        recall_score(y_test, y_pred, pos_label="spam", zero_division=0)
    )
    print(
        "F1 Score: ",
        f1_score(y_test, y_pred, pos_label="spam", zero_division=0)
    )

    print("Confusion Matrix:")
    print(confusion_matrix(
        y_test,
        y_pred,
        labels=["spam", "not_spam"]
    ))
