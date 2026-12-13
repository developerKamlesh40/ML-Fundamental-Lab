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
