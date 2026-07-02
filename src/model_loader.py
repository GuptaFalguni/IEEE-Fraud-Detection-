"""Load all model artifacts once at import time. Used by the Flask API."""
import os
import joblib
import json

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'models')

def _load_all():
    """Load models, encoders, and config from disk."""
    print(f"Loading models from: {MODEL_DIR}")

    xgb_model = joblib.load(os.path.join(MODEL_DIR, 'xgb_model.pkl'))
    lgb_model = joblib.load(os.path.join(MODEL_DIR, 'lgb_model.pkl'))
    label_encoders = joblib.load(os.path.join(MODEL_DIR, 'label_encoders.pkl'))

    with open(os.path.join(MODEL_DIR, 'preprocessing_state.json'), 'r') as f:
        state = json.load(f)

    print(f"  XGBoost: loaded")
    print(f"  LightGBM: loaded")
    print(f"  Encoders: {len(label_encoders)} columns")
    print(f"  Threshold: {state['optimal_threshold']:.4f}")
    print("Models ready.")

    return xgb_model, lgb_model, label_encoders, state

# Load at import time (eager loading)
xgb_model, lgb_model, label_encoders, state = _load_all()