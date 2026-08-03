# Transaction Fraud Detection (IEEE-CIS)

End-to-end machine learning project to detect fraudulent e-commerce transactions using the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) dataset.

**Focus models:** Logistic Regression · XGBoost · LightGBM

---

## Results (from `transaction_fraud_detection.ipynb`)

| Model | ROC-AUC | PR-AUC | Recall | Precision |
|-------|---------|--------|--------|-----------|
| Baseline (most frequent) | 0.500 | 0.035 | 0.00 | 0.00 |
| Logistic Regression (tuned) | 0.865 | 0.429 | 0.73 | 0.14 |
| XGBoost (tuned) | 0.926 | 0.621 | 0.81 | 0.22 |
| **LightGBM (tuned, best)** | **0.963** | **0.765** | **0.84** | **0.38** |

**Business read:** ~84% of fraud caught, with reviewable false alarms (~4.9% FPR). Prefer Recall / PR-AUC over Accuracy (fraud rate ≈ 3.5%).

---

## What’s included

| Path | Description |
|------|-------------|
| `transaction_fraud_detection.ipynb` | Main notebook (business framing → EDA → models → SHAP → save) |
| `models/` | Saved LightGBM model + feature columns + label encoders |
| `fraud_detection.ipynb` | Earlier full pipeline notebook |
| `app.py` + `src/` + `templates/` | Optional Flask API for scoring |
| `requirements.txt` | Python dependencies |
| `ieee-fraud-detection/` | Dataset folder (**not in Git** — download from Kaggle) |

---

## Setup

```bash
python -m venv venv

# Windows PowerShell
.\venv\Scripts\Activate.ps1

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Dataset

1. Download from [Kaggle IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data)
2. Place CSVs in `ieee-fraud-detection/`:
   - `train_transaction.csv`
   - `train_identity.csv`
   - (optional) test files

### Run the notebook

```bash
jupyter notebook transaction_fraud_detection.ipynb
```

Run cells top to bottom. Best model is saved under `models/`.

### Optional: Flask API

```bash
python app.py
```

Opens at `http://localhost:5001`.

---

## Pipeline overview

1. Business understanding & problem framing  
2. Data load, inspection, EDA  
3. Cleaning, imbalance handling, feature engineering  
4. Encoding, scaling, stratified train/test split  
5. Baseline → LR / XGBoost / LightGBM  
6. Cross-validation & hyperparameter tuning  
7. Evaluation, comparison, SHAP explainability  
8. Business insights, model save, limitations, conclusion  

---

## Tech stack

- Python, pandas, NumPy, scikit-learn  
- XGBoost, LightGBM, SHAP  
- Jupyter, joblib  
- Flask (optional serving)

---

## Notes

- Dataset files are excluded via `.gitignore` (too large for GitHub).  
- Model artifacts in `models/` are included so the project can be cloned and inspected without full retraining.  
- Thresholding in production should use FP/FN business costs, not only the default 0.5 cut-off.
