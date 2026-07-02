"""Flask API for fraud detection model serving."""
import os
import uuid
from flask import Flask, request, jsonify, render_template, send_file
import numpy as np
import pandas as pd
from src.model_loader import xgb_model, lgb_model, label_encoders, state
from src.preprocessing import preprocess_for_prediction, reduce_memory_usage

app = Flask(__name__)

THRESHOLD = state['optimal_threshold']
TOP_FEATURES = state['top_features']
UPLOAD_FOLDER = 'outputs'

@app.route('/')
def index():
    """Serve the frontend HTML page."""
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model': 'xgboost + lightgbm ensemble',
        'threshold': THRESHOLD,
        'n_features': len(TOP_FEATURES),
        'scores': state['model_scores']
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Accept transaction features as JSON, return fraud probability."""
    try:
        data = request.get_json()
        if data is None:
            return jsonify({'error': 'No JSON body provided'}), 400

        df = pd.DataFrame([data])
        for feature in TOP_FEATURES:
            if feature not in df.columns:
                df[feature] = np.nan

        X = df[TOP_FEATURES].replace([np.inf, -np.inf], np.nan)

        xgb_prob = float(xgb_model.predict_proba(X)[:, 1][0])
        lgb_prob = float(lgb_model.predict_proba(X)[:, 1][0])
        ensemble_prob = xgb_prob * 0.6 + lgb_prob * 0.4
        is_fraud = ensemble_prob >= THRESHOLD

        return jsonify({
            'fraud_probability': round(ensemble_prob, 6),
            'is_fraud': bool(is_fraud),
            'threshold_used': THRESHOLD,
            'model_scores': {'xgboost': round(xgb_prob, 6), 'lightgbm': round(lgb_prob, 6)}
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_csv', methods=['POST'])
def predict_csv():
    """Accept CSV file upload, preprocess, predict, return results."""
    try:
        if 'transaction_file' not in request.files:
            return jsonify({'error': 'No transaction file uploaded'}), 400

        transaction_file = request.files['transaction_file']
        transaction_df = pd.read_csv(transaction_file)
        transaction_ids = transaction_df['TransactionID'].copy()

        # Handle optional identity file
        if 'identity_file' in request.files and request.files['identity_file'].filename:
            identity_file = request.files['identity_file']
            identity_df = pd.read_csv(identity_file)
        else:
            identity_df = pd.DataFrame(columns=['TransactionID'])

        # Preprocess
        X_test = preprocess_for_prediction(transaction_df, identity_df, label_encoders, state)

        # Predict
        xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
        lgb_probs = lgb_model.predict_proba(X_test)[:, 1]
        ensemble_probs = xgb_probs * 0.6 + lgb_probs * 0.4
        decisions = (ensemble_probs >= THRESHOLD).astype(int)

        # Create results DataFrame
        results = pd.DataFrame({
            'TransactionID': transaction_ids,
            'fraud_probability': ensemble_probs,
            'is_fraud': decisions
        })

        # Save to file
        output_filename = f'predictions_{uuid.uuid4().hex[:8]}.csv'
        output_path = os.path.join(UPLOAD_FOLDER, output_filename)
        results.to_csv(output_path, index=False)

        # Return summary + preview
        preview = results.nlargest(20, 'fraud_probability').to_dict('records')

        return jsonify({
            'total_transactions': len(results),
            'fraud_count': int(decisions.sum()),
            'fraud_rate': float(decisions.mean()),
            'mean_probability': float(ensemble_probs.mean()),
            'preview': preview,
            'output_file': output_filename
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download/<filename>')
def download(filename):
    """Download the results CSV file."""
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if os.path.exists(filepath):
        return send_file(filepath, as_attachment=True)
    return jsonify({'error': 'File not found'}), 404

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5001)