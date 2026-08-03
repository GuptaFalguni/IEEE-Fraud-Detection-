# Transaction Fraud Detection

Machine learning project to detect fraudulent online transactions using the
[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) dataset
(IEEE Computational Intelligence Society + Vesta).

**Models compared:** Logistic Regression · XGBoost · LightGBM

---

## Best model

**LightGBM (tuned)** saved in `models/`

| Metric | Score |
|--------|-------|
| ROC-AUC | 0.963 |
| PR-AUC | 0.765 |
| Recall | 0.843 |
| Precision | 0.385 |
| F1 | 0.528 |

Fraud rate in data ≈ **3.5%**, so Accuracy alone is not a good success metric.

---

## Repository contents

```text
IEEE-Fraud-Detection-/
├── transaction_fraud_detection.ipynb   # Full end-to-end notebook
├── models/
│   ├── best_lgbm_fraud_model.joblib    # Trained LightGBM model
│   ├── feature_columns.joblib          # Feature name list used at train time
│   └── label_encoders.joblib           # Categorical encoders
├── requirements.txt                    # Python packages to run the notebook
├── README.md
└── .gitignore
```

Dataset CSVs are **not** in this repo (too large). Download them separately.

---

## How to run

### 1. Install packages
```bash
pip install -r requirements.txt
```

### 2. Add dataset
Download from [Kaggle](https://www.kaggle.com/c/ieee-fraud-detection/data) and place in:

```text
ieee-fraud-detection/
  train_transaction.csv
  train_identity.csv
```

### 3. Open the notebook
```bash
jupyter notebook transaction_fraud_detection.ipynb
```

Run cells top to bottom.

### 4. Load the saved model (optional)
```python
import joblib
from pathlib import Path

model = joblib.load(Path("models") / "best_lgbm_fraud_model.joblib")
features = joblib.load(Path("models") / "feature_columns.joblib")
encoders = joblib.load(Path("models") / "label_encoders.joblib")
```

---

## Notebook pipeline

1. Business understanding & problem statement  
2. Load & inspect data  
3. EDA (univariate / bivariate / multivariate)  
4. Data quality assessment & cleaning  
5. Class imbalance analysis  
6. Feature engineering, encoding, scaling  
7. Stratified train/test split  
8. Baseline → Logistic Regression / XGBoost / LightGBM  
9. Cross-validation & hyperparameter tuning  
10. Evaluation, model comparison, SHAP explainability  
11. Business insights, save model, limitations, conclusion  

---

## Model comparison (test set)

| Model | ROC-AUC | PR-AUC | Recall | Precision |
|-------|---------|--------|--------|-----------|
| Baseline | 0.500 | 0.035 | 0.00 | 0.00 |
| Logistic Regression (tuned) | 0.865 | 0.429 | 0.73 | 0.14 |
| XGBoost (tuned) | 0.926 | 0.621 | 0.81 | 0.22 |
| **LightGBM (tuned)** | **0.963** | **0.765** | **0.84** | **0.38** |

---

## Key takeaways

- Class imbalance (~28:1) requires class weights and PR/ROC metrics  
- Engineered signals used: `hour`, `amt_decimal`, `is_free_email`, `has_identity`, `TransactionAmt_log`  
- Top model drivers include card, time, amount, and address features  
- SHAP used for global + local explanation of LightGBM predictions  

---

## Dataset

[IEEE-CIS Fraud Detection on Kaggle](https://www.kaggle.com/c/ieee-fraud-detection)
