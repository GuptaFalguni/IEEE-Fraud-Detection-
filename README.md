# Transaction Fraud Detection — IEEE-CIS Dataset

End-to-end machine learning pipeline for identifying fraudulent transactions, from exploratory analysis through model training to a deployed Flask API with a web frontend.

## Results

| Model | ROC-AUC | PR-AUC |
|-------|---------|--------|
| Logistic Regression (baseline) | 0.8725 | 0.4517 |
| LightGBM | 0.9300 | 0.6336 |
| **XGBoost (best)** | **0.9534** | **0.6994** |
| Ensemble (0.6 XGB + 0.4 LGB) | 0.9507 | 0.6835 |

**At optimal threshold (0.8453):**
- Precision: 72.7% (alerts that are real fraud)
- Recall: 60.1% (fraud cases caught)
- False alarm rate: 0.82% of legitimate transactions

## Key Findings

- Velocity features (transaction count per card/day) are the strongest fraud predictors
- Temporal patterns: fraud peaks at 5–10 AM when legitimate activity is lowest
- Product category C has 5.7x higher fraud rate than category W
- Free email domains (gmail, yahoo) have 38% higher fraud rate
- SHAP analysis confirms card-level aggregation features dominate model decisions

## Project Structure

```
Project/
├── fraud_detection.ipynb   # Full ML pipeline (EDA → training → evaluation)
├── app.py                  # Flask API serving predictions
├── requirements.txt        # Python dependencies
├── README.md
├── .gitignore
├── templates/
│   └── index.html          # Web frontend for CSV upload
├── src/
│   ├── __init__.py
│   ├── preprocessing.py    # Feature engineering & encoding functions
│   ├── model_loader.py     # Eager model loading at startup
│   └── predict.py          # Batch inference script
├── outputs/
│   ├── plots/              # EDA and evaluation visualizations
│   ├── models/             # Serialized model artifacts (.pkl)
│   └── results/
│       └── results.json    # Training metrics
└── ieee-fraud-detection/   # Kaggle dataset (not in repo)
```

## How to Run

### 1. Environment Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Train Models (Jupyter Notebook)

```bash
jupyter notebook fraud_detection.ipynb
```

Run all cells top-to-bottom. This produces model artifacts in `outputs/models/`.

### 3. Batch Predictions

```bash
python -m src.predict
```

Generates `outputs/submission.csv` with fraud probabilities for the test set.

### 4. Start the API

```bash
python app.py
```

The server starts at `http://localhost:5001`.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web frontend — upload CSVs and view predictions |
| GET | `/health` | Model status, threshold, feature count |
| POST | `/predict` | Single transaction (JSON body) → fraud probability |
| POST | `/predict_csv` | Upload transaction CSV → batch predictions |
| GET | `/download/<filename>` | Download prediction results CSV |

### Example: Single Prediction

```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{"TransactionAmt": 150.0, "card1": 1234, "ProductCD": 0}'
```

### Example: CSV Upload (via frontend)

Open `http://localhost:5001` in a browser, upload a transaction CSV (and optionally an identity CSV), and view/download results.

## Tech Stack

- Python 3.13, pandas, numpy, scikit-learn
- XGBoost, LightGBM, SHAP
- Flask (API + web frontend)
- Jupyter Notebook (development)

## Dataset

Download from [Kaggle IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data).
Place CSV files in the `ieee-fraud-detection/` folder.
