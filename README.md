# ML Fundamentals Lab

A hands-on machine learning learning repository covering core ML concepts (feature scaling, vectorization, classification, clustering, dimensionality reduction, cross-validation, and hyperparameter tuning) along with an end-to-end **Customer Churn Prediction System**.

---

## Repository Structure

```text
ml-fundamentals-lab/
├── customer-churn-prediction-system/   # End-to-end churn prediction & FastAPI service
│   └── README.md                       # Detailed project documentation
├── data/
│   └── spam.csv                        # Sample spam/not-spam dataset
├── src/
│   ├── test_environment.py             # Verifies installed ML packages
│   ├── feature_scaling.py              # Manual & scikit-learn MinMax / Standard scaling
│   ├── scaling_comparison.py           # Compares scaling techniques
│   ├── vectorization_demo.py           # Text feature extraction demo
│   ├── spam_classification.py          # Spam dataset exploration
│   ├── spam_classification_v2.py       # Spam classification model
│   ├── customer_classification.py      # Customer classification practice script
│   ├── algorithm_comparison.py         # Compares multiple ML algorithms
│   ├── cross_validation_demo.py        # K-fold cross-validation demo
│   ├── grid_search_demo.py             # Hyperparameter search with GridSearchCV
│   ├── kmeans_clustering.py            # Unsupervised clustering with K-Means
│   └── pca_demo.py                     # Dimensionality reduction with PCA
├── activate_venv.bat                   # One-click Windows launcher to activate venv
├── requirements.txt                    # Core Python dependencies
└── README.md
```

---

## Topics Covered

- **Feature Scaling** (`src/feature_scaling.py`, `src/scaling_comparison.py`): Normalizing and standardizing numerical features using manual formulas, `MinMaxScaler`, and `StandardScaler` so features on different scales contribute fairly to models.
- **Text Vectorization & Spam Classification** (`src/vectorization_demo.py`, `src/spam_classification.py`, `src/spam_classification_v2.py`): Converting raw text messages into numerical vectors and training classifiers to distinguish spam from legitimate messages.
- **Supervised Classification & Model Comparison** (`src/customer_classification.py`, `src/algorithm_comparison.py`): Building classification workflows on tabular data and comparing how different ML algorithms perform on the same problem.
- **Cross-Validation & Hyperparameter Tuning** (`src/cross_validation_demo.py`, `src/grid_search_demo.py`): Evaluating model generalization across multiple data splits with K-fold cross-validation and searching for optimal hyperparameters using `GridSearchCV`.
- **Unsupervised Learning (K-Means & PCA)** (`src/kmeans_clustering.py`, `src/pca_demo.py`): Discovering patterns without labels by grouping similar data points with K-Means clustering and reducing feature dimensions with Principal Component Analysis (PCA).
- **End-to-End ML & Model Deployment** (`customer-churn-prediction-system/`): Building a complete pipeline from synthetic data generation, preprocessing, tuning, and model persistence (`joblib`) to batch CSV inference and serving live predictions via a FastAPI REST API.

---

## Setup & Environment

### Windows Quick Start
Double-click `activate_venv.bat` to open a Command Prompt in the repository root with `(venv)` activated.

### Manual Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

To verify the environment:
```powershell
python src/test_environment.py
```

---

## Running the Lab Scripts

Activate `venv`, then run any script from `src/` (or the root, depending on the script):
```powershell
cd src
python feature_scaling.py
python spam_classification.py
```

---

## Projects

- **[Customer Churn Prediction System](./customer-churn-prediction-system/README.md)** — Synthetic data generation, model training/tuning, batch CSV prediction, and a FastAPI REST API (`customer-churn-prediction-system/run_api.bat`).
