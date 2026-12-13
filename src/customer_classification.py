
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Features: Age, Annual Income (in thousands)
X = np.array([
    [22, 25],
    [25, 30],
    [28, 35],
    [35, 60],
    [40, 65],
    [45, 70],
    [50, 90],
    [55, 95],
    [60, 100],
    [32, 55],
    [48, 85],
    [26, 28]
])

# Target: 0 = Not Purchased, 1 = Purchased
y = np.array([
    0, 0, 0, 1, 1, 1,
    1, 1, 1, 1, 1, 0
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Scale features for KNN
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create models
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    "KNN": KNeighborsClassifier(n_neighbors=3)
}

# Train and evaluate
for name, model in models.items():

    if name == "KNN":
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\n{name}")
    print("Actual:    ", y_test)
    print("Predicted: ", predictions)
    print("Accuracy:  ", accuracy)
