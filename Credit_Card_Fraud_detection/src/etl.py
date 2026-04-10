# """
# etl.py — Complete ETL Pipeline for Credit Card Fraud Detection
# Extract → Transform → Load

# Steps:
#   A. Extract : Load CSV, validate schema, check nulls/duplicates, show class imbalance
#   B. Transform: Drop unneeded cols, encode categoricals, scale numerics, SMOTE, train/test split
#   C. Load    : Save to SQLite (transactions table), save scaler/features
# """

# import sys
# import json
# import sqlite3
# import numpy as np
# import pandas as pd
# from pathlib import Path
# from datetime import datetime

# import joblib
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from sklearn.model_selection import train_test_split

# # Add project root to path so src/ imports work
# sys.path.insert(0, str(Path(__file__).resolve().parent))
# from utils import (
#     get_logger, ensure_dirs, save_feature_names,
#     PROJECT_ROOT, DATA_DIR, DB_DIR, MODEL_DIR,
#     DB_PATH, RAW_CSV, SCALER_PATH, FEATURES_PATH
# )

# logger = get_logger("ETL")

# # ─────────────────────────────────────────────────────────────────────────────
# # SMOTE implemented from scratch (no imbalanced-learn dependency)
# # ─────────────────────────────────────────────────────────────────────────────

# def smote_manual(X: np.ndarray, y: np.ndarray, random_state: int = 42) -> tuple:
#     """
#     Synthetic Minority Over-sampling Technique (SMOTE).
#     Generates synthetic samples for the minority class using k-NN interpolation.
#     """
#     rng = np.random.default_rng(random_state)
#     minority_class = 1
#     majority_class = 0

#     X_min = X[y == minority_class]
#     X_maj = X[y == majority_class]

#     n_synthetic = len(X_maj) - len(X_min)   # balance to 1:1
#     k = 5                                    # number of nearest neighbours

#     logger.info(f"SMOTE: minority={len(X_min)}, majority={len(X_maj)}, "
#                 f"generating {n_synthetic} synthetic samples")

#     # Compute pairwise distances within minority class (vectorised)
#     diffs = X_min[:, np.newaxis, :] - X_min[np.newaxis, :, :]   # (m,m,f)
#     dists = np.sqrt((diffs ** 2).sum(axis=2))                    # (m,m)
#     np.fill_diagonal(dists, np.inf)

#     synthetic = []
#     indices = rng.integers(0, len(X_min), size=n_synthetic)

#     for idx in indices:
#         # Find k nearest neighbours
#         nn_ids = np.argsort(dists[idx])[:k]
#         nn = rng.choice(nn_ids)
#         alpha = rng.random()
#         sample = X_min[idx] + alpha * (X_min[nn] - X_min[idx])
#         synthetic.append(sample)

#     X_synthetic = np.vstack(synthetic)
#     y_synthetic = np.ones(len(X_synthetic), dtype=int)

#     X_resampled = np.vstack([X, X_synthetic])
#     y_resampled = np.concatenate([y, y_synthetic])

#     # Shuffle
#     perm = rng.permutation(len(X_resampled))
#     return X_resampled[perm], y_resampled[perm]


# # ─────────────────────────────────────────────────────────────────────────────
# # A. EXTRACT
# # ─────────────────────────────────────────────────────────────────────────────

# def extract(csv_path: Path = RAW_CSV) -> pd.DataFrame:
#     """Load CSV and perform initial validation."""
#     logger.info("=" * 60)
#     logger.info("PHASE A — EXTRACT")
#     logger.info("=" * 60)

#     # --- Load ---
#     logger.info(f"Loading dataset from: {csv_path}")
#     df = pd.read_csv(csv_path)
#     logger.info(f"Raw shape: {df.shape}")

#     # --- Schema validation ---
#     required_cols = {"TransactionID", "TransactionDate", "Amount",
#                      "MerchantID", "TransactionType", "Location", "IsFraud"}
#     missing = required_cols - set(df.columns)
#     if missing:
#         raise ValueError(f"Missing required columns: {missing}")
#     logger.info("Schema validation PASSED ✓")

#     # --- Null check ---
#     null_counts = df.isnull().sum()
#     total_nulls = null_counts.sum()
#     logger.info(f"Null values per column:\n{null_counts.to_string()}")
#     logger.info(f"Total nulls: {total_nulls}")

#     # --- Duplicate check ---
#     dupes = df.duplicated().sum()
#     logger.info(f"Duplicate rows: {dupes}")

#     # --- Class imbalance ---
#     vc = df["IsFraud"].value_counts()
#     ratio = vc[1] / len(df) * 100
#     logger.info(f"Class distribution:\n  Not Fraud (0): {vc[0]:,}\n  Fraud     (1): {vc[1]:,}")
#     logger.info(f"Fraud rate: {ratio:.2f}%  — highly imbalanced dataset")

#     return df


# # ─────────────────────────────────────────────────────────────────────────────
# # B. TRANSFORM
# # ─────────────────────────────────────────────────────────────────────────────

# def transform(df: pd.DataFrame):
#     """
#     Full preprocessing pipeline:
#       1. Drop columns not useful for modelling
#       2. Parse date → extract temporal features
#       3. Remove duplicates / handle nulls
#       4. Encode categoricals (Label Encoding)
#       5. Scale numerics (StandardScaler)
#       6. SMOTE oversampling
#       7. Stratified 80/20 train-test split
#     Returns X_train, X_test, y_train, y_test, df_clean, feature_names, scaler
#     """
#     logger.info("=" * 60)
#     logger.info("PHASE B — TRANSFORM")
#     logger.info("=" * 60)

#     df = df.copy()

#     # ── 1. Drop irrelevant columns ──────────────────────────────────────────
#     # TransactionID is a surrogate key — no predictive signal
#     drop_cols = ["TransactionID"]
#     df.drop(columns=drop_cols, inplace=True)
#     logger.info(f"Dropped columns: {drop_cols}")

#     # ── 2. Parse date → temporal features ───────────────────────────────────
#     df["TransactionDate"] = pd.to_datetime(df["TransactionDate"], format="%d-%m-%Y",
#                                            errors="coerce")
#     df["DayOfWeek"]  = df["TransactionDate"].dt.dayofweek   # 0=Mon … 6=Sun
#     df["DayOfMonth"] = df["TransactionDate"].dt.day
#     df["Month"]      = df["TransactionDate"].dt.month
#     df.drop(columns=["TransactionDate"], inplace=True)
#     logger.info("Extracted temporal features: DayOfWeek, DayOfMonth, Month")

#     # ── 3. Handle nulls & duplicates ────────────────────────────────────────
#     before = len(df)
#     df.dropna(inplace=True)
#     df.drop_duplicates(inplace=True)
#     logger.info(f"Rows after cleaning: {len(df):,}  (removed {before - len(df):,})")

#     # ── 4. Encode categoricals ───────────────────────────────────────────────
#     cat_cols = ["TransactionType", "Location"]
#     le = LabelEncoder()
#     for col in cat_cols:
#         df[col] = le.fit_transform(df[col].astype(str))
#         uniq = df[col].nunique()
#         logger.info(f"Label-encoded '{col}': {uniq} categories")

#     # ── 5. Separate features / target ───────────────────────────────────────
#     TARGET = "IsFraud"
#     feature_names = [c for c in df.columns if c != TARGET]
#     X = df[feature_names].values
#     y = df[TARGET].values

#     logger.info(f"Feature set: {feature_names}")
#     logger.info(f"X shape: {X.shape}  |  y fraud rate: {y.mean()*100:.2f}%")

#     # ── 6. Scale numerics ────────────────────────────────────────────────────
#     scaler = StandardScaler()
#     X_scaled = scaler.fit_transform(X)
#     logger.info("Numerical features scaled with StandardScaler ✓")

#     # ── 7. SMOTE ─────────────────────────────────────────────────────────────
#     logger.info("Applying SMOTE to address class imbalance …")
#     X_smote, y_smote = smote_manual(X_scaled, y, random_state=42)
#     logger.info(f"After SMOTE — X: {X_smote.shape}  |  fraud rate: {y_smote.mean()*100:.2f}%")

#     # ── 8. Train / Test split ─────────────────────────────────────────────────
#     X_train, X_test, y_train, y_test = train_test_split(
#         X_smote, y_smote, test_size=0.20, random_state=42, stratify=y_smote
#     )
#     logger.info(f"Train set: {X_train.shape}  |  Test set: {X_test.shape}")

#     # y and y_smote are returned so load() can persist them for evaluate.py
#     return X_train, X_test, y_train, y_test, df, feature_names, scaler, y, y_smote


# # ─────────────────────────────────────────────────────────────────────────────
# # C. LOAD
# # ─────────────────────────────────────────────────────────────────────────────

# def load(df_clean: pd.DataFrame, scaler, feature_names: list,
#          X_train: np.ndarray, X_test: np.ndarray,
#          y_train: np.ndarray, y_test: np.ndarray,
#          y_raw: np.ndarray, y_smote: np.ndarray):
#     """
#     Persist all artefacts:
#       • SQLite — transactions table (cleaned data)
#       • SQLite — model_performance table (schema, filled after training)
#       • joblib — StandardScaler (scaler.pkl)
#       • joblib — train/test splits (splits.pkl)  ← required by evaluate.py
#       • numpy  — y_raw.npy                       ← required by evaluate.py
#       • numpy  — y_smote.npy                     ← required by evaluate.py
#       • JSON   — feature names (feature_names.json)
#     """
#     logger.info("=" * 60)
#     logger.info("PHASE C — LOAD")
#     logger.info("=" * 60)

#     ensure_dirs()

#     # ── SQLite: transactions table ────────────────────────────────────────────
#     conn = sqlite3.connect(DB_PATH)
#     try:
#         df_clean.to_sql("transactions", conn, if_exists="replace", index=False)
#         logger.info(f"Saved {len(df_clean):,} rows → SQLite table 'transactions'")

#         # Create model_performance table (populated after training)
#         conn.execute("""
#             CREATE TABLE IF NOT EXISTS model_performance (
#                 id            INTEGER PRIMARY KEY AUTOINCREMENT,
#                 model_name    TEXT    NOT NULL,
#                 accuracy      REAL,
#                 precision_    REAL,
#                 recall        REAL,
#                 f1_score      REAL,
#                 roc_auc       REAL,
#                 trained_at    TEXT
#             )
#         """)
#         conn.commit()
#         logger.info("Created 'model_performance' table in SQLite ✓")
#     finally:
#         conn.close()

#     # ── Save scaler ───────────────────────────────────────────────────────────
#     joblib.dump(scaler, SCALER_PATH)
#     logger.info(f"Scaler saved → {SCALER_PATH}")

#     # ── Save train/test splits ────────────────────────────────────────────────
#     # Required by evaluate.py so it can load test data without re-running ETL
#     splits_path = MODEL_DIR / "splits.pkl"
#     joblib.dump((X_train, X_test, y_train, y_test), splits_path)
#     logger.info(f"Train/test splits saved → {splits_path}")

#     # ── Save raw and SMOTE labels for class-imbalance chart ──────────────────
#     # Required by evaluate.py → plot_class_imbalance()
#     np.save(MODEL_DIR / "y_raw.npy",   y_raw)
#     np.save(MODEL_DIR / "y_smote.npy", y_smote)
#     logger.info("y_raw.npy and y_smote.npy saved → models/")

#     # ── Save feature names ────────────────────────────────────────────────────
#     save_feature_names(feature_names)
#     logger.info(f"Feature names saved → {FEATURES_PATH}")

#     logger.info("ETL pipeline complete ✓")


# # ─────────────────────────────────────────────────────────────────────────────
# # Entrypoint
# # ─────────────────────────────────────────────────────────────────────────────

# def run_etl():
#     """Execute the full ETL pipeline and return train/test splits."""
#     ensure_dirs()
#     df_raw = extract()
#     X_train, X_test, y_train, y_test, df_clean, feature_names, scaler, y_raw, y_smote = transform(df_raw)
#     load(df_clean, scaler, feature_names,
#          X_train, X_test, y_train, y_test,
#          y_raw, y_smote)
#     return X_train, X_test, y_train, y_test, feature_names, scaler


# if __name__ == "__main__":
#     run_etl()


"""
etl.py — Complete ETL Pipeline for Credit Card Fraud Detection  (v2)
Extract → Transform → Load

Changes over v1:
  • Phase A: exports data_stats.json (distribution, missing values, class
    imbalance) — consumed by the dashboard's Data Explorer page.
  • Phase C: also saves label_encoders.json so the dashboard never has to
    re-fit encoders from the CSV.
  • Better section headers and logging throughout.
  • All original pipeline logic is preserved unchanged for backwards
    compatibility with the already-trained model files.
"""

import sys
import json
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    get_logger, ensure_dirs, save_feature_names,
    PROJECT_ROOT, DATA_DIR, DB_DIR, MODEL_DIR,
    DB_PATH, RAW_CSV, SCALER_PATH, FEATURES_PATH,
    DATA_STATS_PATH, LABEL_ENCODERS_PATH,
)

logger = get_logger("ETL")


# ─────────────────────────────────────────────────────────────────────────────
# SMOTE implemented from scratch (no imbalanced-learn dependency)
# ─────────────────────────────────────────────────────────────────────────────

def smote_manual(X: np.ndarray, y: np.ndarray, random_state: int = 42) -> tuple:
    """
    Synthetic Minority Over-sampling Technique (SMOTE).
    Generates synthetic samples for the minority class using k-NN interpolation.
    """
    rng = np.random.default_rng(random_state)

    X_min = X[y == 1]
    X_maj = X[y == 0]
    n_synthetic = len(X_maj) - len(X_min)
    k = 5

    logger.info(f"SMOTE: minority={len(X_min):,}, majority={len(X_maj):,}, "
                f"generating {n_synthetic:,} synthetic samples")

    diffs = X_min[:, np.newaxis, :] - X_min[np.newaxis, :, :]
    dists = np.sqrt((diffs ** 2).sum(axis=2))
    np.fill_diagonal(dists, np.inf)

    synthetic = []
    indices = rng.integers(0, len(X_min), size=n_synthetic)
    for idx in indices:
        nn_ids = np.argsort(dists[idx])[:k]
        nn     = rng.choice(nn_ids)
        alpha  = rng.random()
        synthetic.append(X_min[idx] + alpha * (X_min[nn] - X_min[idx]))

    X_synthetic = np.vstack(synthetic)
    y_synthetic = np.ones(len(X_synthetic), dtype=int)

    X_resampled = np.vstack([X, X_synthetic])
    y_resampled = np.concatenate([y, y_synthetic])

    perm = rng.permutation(len(X_resampled))
    return X_resampled[perm], y_resampled[perm]


# ─────────────────────────────────────────────────────────────────────────────
# A. EXTRACT
# ─────────────────────────────────────────────────────────────────────────────

def extract(csv_path: Path = RAW_CSV) -> pd.DataFrame:
    """Load CSV and perform initial validation."""
    logger.info("=" * 60)
    logger.info("PHASE A — EXTRACT")
    logger.info("=" * 60)

    logger.info(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    logger.info(f"Raw shape: {df.shape}")

    required_cols = {
        "TransactionID", "TransactionDate", "Amount",
        "MerchantID", "TransactionType", "Location", "IsFraud",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    logger.info("Schema validation PASSED ✓")

    null_counts = df.isnull().sum()
    logger.info(f"Null values per column:\n{null_counts.to_string()}")
    logger.info(f"Total nulls: {null_counts.sum()}")

    dupes = df.duplicated().sum()
    logger.info(f"Duplicate rows: {dupes}")

    vc    = df["IsFraud"].value_counts()
    ratio = vc[1] / len(df) * 100
    logger.info(
        f"Class distribution:\n  Not Fraud (0): {vc[0]:,}\n  Fraud (1): {vc[1]:,}"
    )
    logger.info(f"Fraud rate: {ratio:.2f}%  — highly imbalanced dataset")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# B. TRANSFORM
# ─────────────────────────────────────────────────────────────────────────────

def transform(df: pd.DataFrame):
    """
    Full preprocessing pipeline (unchanged from v1):
      1. Drop columns not useful for modelling
      2. Parse date → extract temporal features
      3. Remove duplicates / handle nulls
      4. Encode categoricals (Label Encoding)
      5. Scale numerics (StandardScaler)
      6. SMOTE oversampling
      7. Stratified 80/20 train-test split

    NEW in v2: also returns the raw LabelEncoder objects so their mappings
    can be serialised by load().

    Returns:
        X_train, X_test, y_train, y_test,
        df_clean, feature_names, scaler, y_raw, y_smote,
        le_txtype, le_location
    """
    logger.info("=" * 60)
    logger.info("PHASE B — TRANSFORM")
    logger.info("=" * 60)

    df = df.copy()

    # ── 1. Drop irrelevant columns ──────────────────────────────────────────
    df.drop(columns=["TransactionID"], inplace=True)
    logger.info("Dropped columns: ['TransactionID']")

    # ── 2. Parse date → temporal features ───────────────────────────────────
    df["TransactionDate"] = pd.to_datetime(
        df["TransactionDate"], format="%d-%m-%Y", errors="coerce"
    )
    df["DayOfWeek"]  = df["TransactionDate"].dt.dayofweek
    df["DayOfMonth"] = df["TransactionDate"].dt.day
    df["Month"]      = df["TransactionDate"].dt.month
    df.drop(columns=["TransactionDate"], inplace=True)
    logger.info("Extracted temporal features: DayOfWeek, DayOfMonth, Month")

    # ── 3. Handle nulls & duplicates ────────────────────────────────────────
    before = len(df)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    logger.info(f"Rows after cleaning: {len(df):,}  (removed {before - len(df):,})")

    # ── 4. Encode categoricals ───────────────────────────────────────────────
    le_txtype   = LabelEncoder().fit(df["TransactionType"].astype(str))
    le_location = LabelEncoder().fit(df["Location"].astype(str))
    df["TransactionType"] = le_txtype.transform(df["TransactionType"].astype(str))
    df["Location"]        = le_location.transform(df["Location"].astype(str))
    logger.info(
        f"Label-encoded 'TransactionType': {le_txtype.classes_.tolist()}"
    )
    logger.info(
        f"Label-encoded 'Location': {le_location.classes_.tolist()}"
    )

    # ── 5. Separate features / target ───────────────────────────────────────
    TARGET        = "IsFraud"
    feature_names = [c for c in df.columns if c != TARGET]
    X = df[feature_names].values
    y = df[TARGET].values
    logger.info(f"Feature set ({len(feature_names)}): {feature_names}")
    logger.info(f"X shape: {X.shape}  |  y fraud rate: {y.mean()*100:.2f}%")

    # ── 6. Scale numerics ────────────────────────────────────────────────────
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    logger.info("Numerical features scaled with StandardScaler ✓")

    # ── 7. SMOTE ─────────────────────────────────────────────────────────────
    logger.info("Applying SMOTE to address class imbalance …")
    X_smote, y_smote = smote_manual(X_scaled, y, random_state=42)
    logger.info(
        f"After SMOTE — X: {X_smote.shape}  |  fraud rate: {y_smote.mean()*100:.2f}%"
    )

    # ── 8. Train / Test split ─────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_smote, y_smote, test_size=0.20, random_state=42, stratify=y_smote
    )
    logger.info(f"Train set: {X_train.shape}  |  Test set: {X_test.shape}")

    return (
        X_train, X_test, y_train, y_test,
        df, feature_names, scaler, y, y_smote,
        le_txtype, le_location,
    )


# ─────────────────────────────────────────────────────────────────────────────
# C. LOAD
# ─────────────────────────────────────────────────────────────────────────────

def load(
    df_clean: pd.DataFrame,
    scaler,
    feature_names: list,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    y_raw: np.ndarray,
    y_smote: np.ndarray,
    le_txtype: LabelEncoder,
    le_location: LabelEncoder,
    df_raw: pd.DataFrame,
):
    """
    Persist all artefacts:
      • SQLite         — transactions table, model_performance table
      • joblib         — StandardScaler, train/test splits
      • numpy          — y_raw.npy, y_smote.npy
      • JSON           — feature_names, label_encoders, data_stats  ← NEW in v2
    """
    logger.info("=" * 60)
    logger.info("PHASE C — LOAD")
    logger.info("=" * 60)

    ensure_dirs()

    # ── SQLite: transactions + model_performance tables ───────────────────────
    conn = sqlite3.connect(DB_PATH)
    try:
        df_clean.to_sql("transactions", conn, if_exists="replace", index=False)
        logger.info(f"Saved {len(df_clean):,} rows → SQLite table 'transactions'")

        conn.execute("""
            CREATE TABLE IF NOT EXISTS model_performance (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name    TEXT NOT NULL,
                accuracy      REAL,
                precision_    REAL,
                recall        REAL,
                f1_score      REAL,
                roc_auc       REAL,
                pr_auc        REAL,
                mcc           REAL,
                brier_score   REAL,
                trained_at    TEXT
            )
        """)
        conn.commit()
        logger.info("Created / verified 'model_performance' table ✓")
    finally:
        conn.close()

    # ── Save scaler ───────────────────────────────────────────────────────────
    joblib.dump(scaler, SCALER_PATH)
    logger.info(f"Scaler saved → {SCALER_PATH.name}")

    # ── Save train/test splits ────────────────────────────────────────────────
    from utils import SPLITS_PATH
    joblib.dump((X_train, X_test, y_train, y_test), SPLITS_PATH)
    logger.info(f"Splits saved → {SPLITS_PATH.name}")

    # ── Save raw and SMOTE labels ─────────────────────────────────────────────
    np.save(MODEL_DIR / "y_raw.npy",   y_raw)
    np.save(MODEL_DIR / "y_smote.npy", y_smote)
    logger.info("y_raw.npy and y_smote.npy saved → models/")

    # ── Save feature names ────────────────────────────────────────────────────
    save_feature_names(feature_names)
    logger.info(f"Feature names saved → {FEATURES_PATH.name}")

    # ── NEW v2: Save label-encoder mappings ───────────────────────────────────
    le_maps = {
        "TransactionType": {
            c: int(i) for i, c in enumerate(le_txtype.classes_)
        },
        "Location": {
            c: int(i) for i, c in enumerate(le_location.classes_)
        },
    }
    with open(LABEL_ENCODERS_PATH, "w") as f:
        json.dump(le_maps, f, indent=2)
    logger.info(f"Label encoders saved → {LABEL_ENCODERS_PATH.name}")

    # ── NEW v2: Save data statistics for the dashboard ────────────────────────
    _save_data_stats(df_raw, y_raw, le_txtype, le_location)

    logger.info("ETL pipeline complete ✓")


def _save_data_stats(
    df_raw: pd.DataFrame,
    y_raw: np.ndarray,
    le_txtype: LabelEncoder,
    le_location: LabelEncoder,
):
    """
    Compute and save a comprehensive statistics dictionary so the dashboard's
    Transaction Analytics page can run without touching the heavy CSV each
    time.
    """
    df = df_raw.copy()

    # Parse date for temporal breakdowns
    df["TransactionDate"] = pd.to_datetime(
        df["TransactionDate"], format="%d-%m-%Y", errors="coerce"
    )
    df["DayOfWeek"]  = df["TransactionDate"].dt.dayofweek
    df["DayOfMonth"] = df["TransactionDate"].dt.day
    df["Month"]      = df["TransactionDate"].dt.month

    fraud    = df[df["IsFraud"] == 1]
    legit    = df[df["IsFraud"] == 0]

    # Amount stats
    amount_stats = {
        "overall": {
            "mean":   round(df["Amount"].mean(), 2),
            "median": round(df["Amount"].median(), 2),
            "std":    round(df["Amount"].std(), 2),
            "min":    round(df["Amount"].min(), 2),
            "max":    round(df["Amount"].max(), 2),
        },
        "fraud": {
            "mean":   round(fraud["Amount"].mean(), 2),
            "median": round(fraud["Amount"].median(), 2),
            "std":    round(fraud["Amount"].std(), 2),
        },
        "legit": {
            "mean":   round(legit["Amount"].mean(), 2),
            "median": round(legit["Amount"].median(), 2),
            "std":    round(legit["Amount"].std(), 2),
        },
        # Histogram buckets (20 bins)
        "hist_edges":  np.histogram(df["Amount"], bins=20)[1].tolist(),
        "hist_fraud":  np.histogram(fraud["Amount"], bins=20)[0].tolist(),
        "hist_legit":  np.histogram(legit["Amount"], bins=20)[0].tolist(),
    }

    # Fraud rate by day of week
    dow_fraud_rate = (
        df.groupby("DayOfWeek")["IsFraud"]
        .mean()
        .reindex(range(7), fill_value=0)
        .round(4)
        .tolist()
    )

    # Fraud rate by month
    month_fraud_rate = (
        df.groupby("Month")["IsFraud"]
        .mean()
        .reindex(range(1, 13), fill_value=0)
        .round(4)
        .tolist()
    )

    # Fraud rate by transaction type
    txtype_fraud = {}
    for label in le_txtype.classes_:
        subset = df[df["TransactionType"] == label]
        txtype_fraud[label] = round(subset["IsFraud"].mean(), 4)

    # Fraud rate by location (top-15 by volume)
    loc_groups = (
        df.groupby("Location")["IsFraud"]
        .agg(["mean", "count"])
        .sort_values("count", ascending=False)
        .head(15)
        .round(4)
    )
    location_fraud = {
        row.Index: {"fraud_rate": round(row.mean, 4), "count": int(row.count)}
        for row in loc_groups.itertuples()
    }

    # Merchant fraud analysis
    merch_groups = (
        df.groupby("MerchantID")["IsFraud"]
        .agg(["mean", "count"])
    )
    high_risk_merchants = (
        merch_groups[merch_groups["count"] >= 5]
        .sort_values("mean", ascending=False)
        .head(10)
    )
    merchant_fraud = {
        str(int(row.Index)): {"fraud_rate": round(row.mean, 4), "count": int(row.count)}
        for row in high_risk_merchants.itertuples()
    }

    stats = {
        "generated_at":     datetime.now().isoformat(),
        "total_records":    int(len(df)),
        "fraud_records":    int(df["IsFraud"].sum()),
        "legit_records":    int((df["IsFraud"] == 0).sum()),
        "fraud_rate":       round(df["IsFraud"].mean(), 6),
        "unique_merchants": int(df["MerchantID"].nunique()),
        "unique_locations": int(df["Location"].nunique()),
        "unique_tx_types":  int(df["TransactionType"].nunique()),
        "date_range": {
            "min": str(df["TransactionDate"].min().date()),
            "max": str(df["TransactionDate"].max().date()),
        },
        "amount_stats":       amount_stats,
        "dow_fraud_rate":     dow_fraud_rate,
        "month_fraud_rate":   month_fraud_rate,
        "txtype_fraud_rate":  txtype_fraud,
        "location_fraud":     location_fraud,
        "high_risk_merchants": merchant_fraud,
        "tx_type_labels":     le_txtype.classes_.tolist(),
        "location_labels":    le_location.classes_.tolist(),
    }

    with open(DATA_STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Data statistics saved → {DATA_STATS_PATH.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Public entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def run_etl():
    """Execute the full ETL pipeline and return train/test splits."""
    ensure_dirs()
    df_raw = extract()
    (
        X_train, X_test, y_train, y_test,
        df_clean, feature_names, scaler, y_raw, y_smote,
        le_txtype, le_location,
    ) = transform(df_raw)
    load(
        df_clean, scaler, feature_names,
        X_train, X_test, y_train, y_test,
        y_raw, y_smote,
        le_txtype, le_location,
        df_raw,
    )
    return X_train, X_test, y_train, y_test, feature_names, scaler


if __name__ == "__main__":
    run_etl()