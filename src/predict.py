"""Batch inference script: loads test data, preprocesses, predicts, saves output."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import joblib
import json
from src.preprocessing import preprocess_for_prediction, load_preprocessing_state

def main():
    print("=" * 60)
    print("FRAUD DETECTION — Batch Inference")
    print("=" * 60)

    # Paths
    data_dir = 'ieee-fraud-detection'
    model_dir = 'outputs/models'
    output_path = 'outputs/submission.csv'

    # Load preprocessing state
    print("\n[1/5] Loading preprocessing state...")
    state = load_preprocessing_state(os.path.join(model_dir, 'preprocessing_state.json'))
    print(f"  Features: {state['n_features']}, Threshold: {state['optimal_threshold']:.4f}")

    # Load models
    print("\n[2/5] Loading models...")
    xgb_model = joblib.load(os.path.join(model_dir, 'xgb_model.pkl'))
    lgb_model = joblib.load(os.path.join(model_dir, 'lgb_model.pkl'))
    label_encoders = joblib.load(os.path.join(model_dir, 'label_encoders.pkl'))
    print(f"  XGBoost: loaded ({type(xgb_model).__name__})")
    print(f"  LightGBM: loaded ({type(lgb_model).__name__})")
    print(f"  Encoders: {len(label_encoders)} columns")

    # Load test data
    print("\n[3/5] Loading test data...")
    test_transaction = pd.read_csv(os.path.join(data_dir, 'test_transaction.csv'))
    test_identity = pd.read_csv(os.path.join(data_dir, 'test_identity.csv'))
    transaction_ids = test_transaction['TransactionID'].copy()
    print(f"  Transactions: {test_transaction.shape}")
    print(f"  Identity: {test_identity.shape}")

    # Preprocess
    print("\n[4/5] Preprocessing...")
    X_test = preprocess_for_prediction(test_transaction, test_identity, label_encoders, state)
    print(f"  Preprocessed shape: {X_test.shape}")

    # Predict
    print("\n[5/5] Generating predictions...")
    xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
    lgb_probs = lgb_model.predict_proba(X_test)[:, 1]

    # Ensemble (same 0.6/0.4 weighting as notebook)
    ensemble_probs = xgb_probs * 0.6 + lgb_probs * 0.4

    # Apply threshold for binary decision
    threshold = state['optimal_threshold']
    decisions = (ensemble_probs >= threshold).astype(int)

    # Create submission
    submission = pd.DataFrame({
        'TransactionID': transaction_ids,
        'fraud_probability': ensemble_probs,
        'is_fraud': decisions
    })

    submission.to_csv(output_path, index=False)

    print(f"\n{'=' * 60}")
    print(f"RESULTS")
    print(f"{'=' * 60}")
    print(f"  Total transactions scored: {len(submission):,}")
    print(f"  Predicted fraud (>{threshold:.4f}): {decisions.sum():,} ({decisions.mean()*100:.2f}%)")
    print(f"  Mean fraud probability: {ensemble_probs.mean():.4f}")
    print(f"  Output saved to: {output_path}")
    print(f"{'=' * 60}")

if __name__ == '__main__':
    main()