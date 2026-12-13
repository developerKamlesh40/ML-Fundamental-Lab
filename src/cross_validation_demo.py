from pathlib import Path
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(PROJECT_ROOT / "data" / "spam.csv")

X = df["message"]
y = df["label"]

# Keep a separate final test dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create a pipeline
model = make_pipeline(
    CountVectorizer(),
    LogisticRegression(max_iter=1000)
)

# Perform 5-fold cross-validation on training data
scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=4,
    scoring="accuracy"
)

print("Cross-validation scores:", scores)
print("Average accuracy:", scores.mean())