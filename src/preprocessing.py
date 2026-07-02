import numpy as np
import pandas as pd
import json
import os

def load_preprocessing_state(state_path='outputs/models/preprocessing_state.json'):
    """Load saved preprocessing constants."""
    with open(state_path, 'r') as f:
        return json.load(f)

def reduce_memory_usage(df):
    """Downcast numeric types to reduce memory."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object and col_type.name != 'category':
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
    return df

def engineer_features(df, state):
    """Apply all feature engineering steps. Mirrors the notebook exactly."""
    risky_hours = state['risky_hours']
    free_emails = state['free_emails']

    # Time features
    df['Transaction_hour'] = (df['TransactionDT'] / 3600) % 24
    df['Transaction_dow'] = ((df['TransactionDT'] / 3600 / 24) % 7).astype(int)
    df['Transaction_day'] = (df['TransactionDT'] / 3600 / 24).astype(int)

    df['hour_sin'] = np.sin(2 * np.pi * df['Transaction_hour'] / 24).astype(np.float32)
    df['hour_cos'] = np.cos(2 * np.pi * df['Transaction_hour'] / 24).astype(np.float32)
    df['dow_sin'] = np.sin(2 * np.pi * df['Transaction_dow'] / 7).astype(np.float32)
    df['dow_cos'] = np.cos(2 * np.pi * df['Transaction_dow'] / 7).astype(np.float32)
    df['is_risky_hour'] = df['Transaction_hour'].astype(int).isin(risky_hours).astype(np.int8)
    df['day_normalized'] = ((df['Transaction_day'] - df['Transaction_day'].min()) /
                            (df['Transaction_day'].max() - df['Transaction_day'].min() + 1)).astype(np.float32)

    # Amount features
    df['TransactionAmt_log'] = np.log1p(df['TransactionAmt']).astype(np.float32)
    df['TransactionAmt_decimal'] = (df['TransactionAmt'] - df['TransactionAmt'].astype(int)).astype(np.float32)
    df['amount_is_round'] = (df['TransactionAmt_decimal'] == 0).astype(np.int8)
    df['amount_cents'] = ((df['TransactionAmt'] * 100) % 100).astype(np.int8)
    df['amount_bin'] = pd.qcut(df['TransactionAmt'], q=10, labels=False, duplicates='drop').astype(np.int8)

    product_amt_mean = df.groupby('ProductCD')['TransactionAmt'].transform('mean')
    df['amount_vs_product_mean'] = (df['TransactionAmt'] / product_amt_mean).astype(np.float32)
    card_amt_mean = df.groupby('card1')['TransactionAmt'].transform('mean')
    df['amount_vs_card_mean'] = (df['TransactionAmt'] / card_amt_mean).astype(np.float32)

    # Velocity features
    group_keys = ['card1', 'card2', 'card5', 'addr1', 'P_emaildomain']
    for key in group_keys:
        df[f'{key}_count'] = df.groupby(key)[key].transform('count').astype(np.float32)
        df[f'{key}_TransactionAmt_mean'] = df.groupby(key)['TransactionAmt'].transform('mean').astype(np.float32)
        df[f'{key}_TransactionAmt_std'] = df.groupby(key)['TransactionAmt'].transform('std').astype(np.float32)
        df[f'{key}_amount_deviation'] = ((df['TransactionAmt'] - df[f'{key}_TransactionAmt_mean']) /
                                          (df[f'{key}_TransactionAmt_std'] + 1)).astype(np.float32)

    df['card1_email_nunique'] = df.groupby('card1')['P_emaildomain'].transform('nunique').astype(np.float32)
    df['email_card_nunique'] = df.groupby('P_emaildomain')['card1'].transform('nunique').astype(np.float32)
    df['addr1_card_nunique'] = df.groupby('addr1')['card1'].transform('nunique').astype(np.float32)
    df['card1_daily_count'] = df.groupby(['card1', 'Transaction_day'])['TransactionID'].transform('count').astype(np.float32)

    # Email features
    df['P_email_is_free'] = df['P_emaildomain'].isin(free_emails).astype(np.int8)
    df['R_email_is_free'] = df['R_emaildomain'].isin(free_emails).astype(np.int8)
    df['P_email_suffix'] = df['P_emaildomain'].apply(lambda x: x.split('.')[-1] if isinstance(x, str) else 'missing')
    df['R_email_suffix'] = df['R_emaildomain'].apply(lambda x: x.split('.')[-1] if isinstance(x, str) else 'missing')
    df['email_match'] = (df['P_emaildomain'] == df['R_emaildomain']).astype(np.int8)

    # Identity features (defensive — column may not exist in all datasets)
    id_cols = [col for col in df.columns if col.startswith('id_') or col.startswith('id-')]
    if 'id_01' in df.columns:
        df['has_identity'] = df['id_01'].notna().astype(np.int8)
    elif 'id-01' in df.columns:
        df['has_identity'] = df['id-01'].notna().astype(np.int8)
    elif len(id_cols) > 0:
        df['has_identity'] = df[id_cols[0]].notna().astype(np.int8)
    else:
        df['has_identity'] = 0

    if 'id_31' in df.columns:
        df['browser_is_mobile'] = df['id_31'].apply(
            lambda x: 1 if isinstance(x, str) and ('mobile' in x.lower() or 'android' in x.lower() or 'ios' in x.lower()) else 0
        ).astype(np.int8)
    else:
        df['browser_is_mobile'] = 0

    if 'id_33' in df.columns:
        df['screen_width'] = df['id_33'].apply(
            lambda x: int(x.split('x')[0]) if isinstance(x, str) and 'x' in x else -1
        ).astype(np.int16)
    else:
        df['screen_width'] = -1

    df['id_missing_count'] = df[id_cols].isnull().sum(axis=1).astype(np.int8) if id_cols else 0

    # M-flag features
    m_cols = [col for col in df.columns if col.startswith('M') and col[1:].isdigit()]
    if m_cols:
        m_data = df[m_cols]
        df['M_true_count'] = (m_data == 'T').sum(axis=1).astype(np.int8)
        df['M_false_count'] = (m_data == 'F').sum(axis=1).astype(np.int8)
        df['M_null_count'] = m_data.isnull().sum(axis=1).astype(np.int8)
        total_non_null = df['M_true_count'] + df['M_false_count']
        df['M_mismatch_ratio'] = (df['M_false_count'] / total_non_null.replace(0, np.nan)).astype(np.float32)

    # Drop temp columns
    drop_cols = ['TransactionID', 'TransactionDT', 'Transaction_hour', 'Transaction_dow', 'Transaction_day']
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    return df

def encode_categoricals(df, label_encoders):
    """Apply saved label encoders to categorical columns."""
    for col, le in label_encoders.items():
        if col in df.columns:
            df[col] = df[col].fillna('__MISSING__').astype(str)
            known_classes = set(le.classes_)
            # Map any unseen value to the first known class (safe fallback)
            fallback = le.classes_[0]
            df[col] = df[col].apply(lambda x: x if x in known_classes else fallback)
            df[col] = le.transform(df[col]).astype(np.int16)
    return df

def preprocess_for_prediction(transaction_df, identity_df, label_encoders, state):
    """Full preprocessing pipeline: merge, engineer, encode, select features."""
    # Merge
    df = transaction_df.merge(identity_df, on='TransactionID', how='left')
    df = reduce_memory_usage(df)

    # Engineer features
    df = engineer_features(df, state)

    # Drop high-missingness columns (>90% missing)
    missing_pct = df.isnull().sum() / len(df)
    high_missing = missing_pct[missing_pct > 0.90].index.tolist()
    df.drop(columns=[c for c in high_missing if c in df.columns], inplace=True)

    # Encode categoricals
    df = encode_categoricals(df, label_encoders)

    # Replace inf with NaN
    df = df.replace([np.inf, -np.inf], np.nan)

    # Select only the features the model was trained on
    top_features = state['top_features']
    missing_features = [f for f in top_features if f not in df.columns]
    for f in missing_features:
        df[f] = 0  # fill missing features with 0

    return df[top_features]