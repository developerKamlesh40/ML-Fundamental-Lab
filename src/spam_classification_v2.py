from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(PROJECT_ROOT / "data" / "spam.csv")

# Separate features and labels
X = df["message"]
y = df["label"]

# print(train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42,
#     stratify=y
# ))

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



# Convert text into numerical vectors
vectorizer = CountVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Create and train model
model = LogisticRegression(max_iter=1000)

model.fit(X_train_vec, y_train)

# Make predictions
y_pred = model.predict(X_test_vec)

# Evaluate model
print("Actual labels:", list(y_test))
print("Predicted labels:", list(y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(
    y_test, y_pred, pos_label="spam"
))

print("Recall:", recall_score(
    y_test, y_pred, pos_label="spam"
))

print("F1 Score:", f1_score(
    y_test, y_pred, pos_label="spam"
))

# Test with new emails
new_emails = [
    "Congratulations you won a free prize",
    "Please send the project report"
]

new_emails_vec = vectorizer.transform(new_emails)

predictions = model.predict(new_emails_vec)

for email, prediction in zip(new_emails, predictions):
    print(f"\nEmail: {email}")
    print(f"Prediction: {prediction}")
    
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["spam", "not_spam"]
)

print("\nConfusion Matrix:")
print(cm)