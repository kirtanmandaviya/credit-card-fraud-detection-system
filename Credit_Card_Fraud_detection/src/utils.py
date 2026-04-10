# import logging
# import os
# import sys
# import json
# from datetime import datetime
# from pathlib import Path


# # Paths
# PROJECT_ROOT = Path(__file__).resolve().parent.parent
# DATA_DIR     = PROJECT_ROOT / "data"
# DB_DIR       = PROJECT_ROOT / "database"
# MODEL_DIR    = PROJECT_ROOT / "models"
# SRC_DIR      = PROJECT_ROOT / "src"

# DB_PATH      = DB_DIR / "fraud_detection.db"
# RAW_CSV      = DATA_DIR / "credit_card_fraud_dataset.csv"

# MODEL_PATHS = {
#     "Logistic Regression": MODEL_DIR / "logistic_model.pkl",
#     "Random Forest":       MODEL_DIR / "rf_model.pkl",
#     "XGBoost":             MODEL_DIR / "xgb_model.pkl",
#     "KNN":                 MODEL_DIR / "knn_model.pkl",
# }

# SCALER_PATH   = MODEL_DIR / "scaler.pkl"
# FEATURES_PATH = MODEL_DIR / "feature_names.json"


# # Logging
# LOG_FORMAT  = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
# DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


# def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
#     logger = logging.getLogger(name)
#     if logger.handlers:
#         return logger
#     logger.setLevel(level)

#     ch = logging.StreamHandler(sys.stdout)
#     ch.setLevel(level)
#     ch.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
#     logger.addHandler(ch)

#     log_dir = PROJECT_ROOT / "logs"
#     log_dir.mkdir(exist_ok=True)
#     fh = logging.FileHandler(log_dir / "fraud_detection.log", encoding="utf-8")
#     fh.setLevel(logging.DEBUG)
#     fh.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
#     logger.addHandler(fh)
#     return logger


# def ensure_dirs():
#     for d in [DATA_DIR, DB_DIR, MODEL_DIR]:
#         d.mkdir(parents=True, exist_ok=True)


# def save_feature_names(features: list):
#     MODEL_DIR.mkdir(parents=True, exist_ok=True)
#     with open(FEATURES_PATH, "w") as f:
#         json.dump(features, f)


# def load_feature_names() -> list:
#     with open(FEATURES_PATH) as f:
#         return json.load(f)


# def risk_level(probability: float) -> str:
#     if probability < 0.30:
#         return "Low"
#     elif probability < 0.65:
#         return "Medium"
#     else:
#         return "High"


# def timestamp() -> str:
#     return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

"""
utils.py — Shared constants, paths, helpers for the Fraud Detection system.

Additions over v1:
  • New artefact paths: cv_results, data_stats, threshold_recommendations,
    model_metadata, label_encoders
  • New loaders for each new artefact
  • compute_relative_risk_score() — centralises the risk-score formula
  • format_number / format_percent — display helpers used by the dashboard
  • PALETTE / DASHBOARD_THEME — colour constants for consistent visual styling
"""

import logging
import sys
import json
from datetime import datetime
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
DB_DIR       = PROJECT_ROOT / "database"
MODEL_DIR    = PROJECT_ROOT / "models"
SRC_DIR      = PROJECT_ROOT / "src"

DB_PATH   = DB_DIR  / "fraud_detection.db"
RAW_CSV   = DATA_DIR / "credit_card_fraud_dataset.csv"

MODEL_PATHS = {
    "Logistic Regression": MODEL_DIR / "logistic_model.pkl",
    "Random Forest":       MODEL_DIR / "rf_model.pkl",
    "XGBoost":             MODEL_DIR / "xgb_model.pkl",
    "KNN":                 MODEL_DIR / "knn_model.pkl",
}

# Core artefacts
SCALER_PATH   = MODEL_DIR / "scaler.pkl"
FEATURES_PATH = MODEL_DIR / "feature_names.json"
SPLITS_PATH   = MODEL_DIR / "splits.pkl"

# New artefacts (v2)
CV_RESULTS_PATH          = MODEL_DIR / "cv_results.json"
DATA_STATS_PATH          = MODEL_DIR / "data_stats.json"
THRESHOLDS_PATH          = MODEL_DIR / "threshold_recommendations.json"
MODEL_METADATA_PATH      = MODEL_DIR / "model_metadata.json"
LABEL_ENCODERS_PATH      = MODEL_DIR / "label_encoders.json"
EVAL_RESULTS_PATH        = MODEL_DIR / "eval_results.json"


# ─────────────────────────────────────────────────────────────────────────────
# Visual constants (shared by evaluate.py and app.py)
# ─────────────────────────────────────────────────────────────────────────────

PALETTE = {
    "Logistic Regression": "#4C72B0",
    "Random Forest":       "#55A868",
    "XGBoost":             "#C44E52",
    "KNN":                 "#8172B2",
}

DASHBOARD_THEME = {
    "bg_primary":    "#0F1117",
    "bg_card":       "#1E2127",
    "bg_card2":      "#2D3139",
    "accent_blue":   "#4C72B0",
    "accent_green":  "#55A868",
    "accent_red":    "#C44E52",
    "accent_yellow": "#F0A500",
    "accent_purple": "#8172B2",
    "text_primary":  "#E0E0E0",
    "text_muted":    "#888888",
    "border":        "#444444",
}


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

LOG_FORMAT  = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    logger.addHandler(ch)

    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    fh = logging.FileHandler(log_dir / "fraud_detection.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    logger.addHandler(fh)
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# Directory helpers
# ─────────────────────────────────────────────────────────────────────────────

def ensure_dirs():
    """Create all required project directories if they don't exist."""
    for d in [DATA_DIR, DB_DIR, MODEL_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Artefact savers / loaders
# ─────────────────────────────────────────────────────────────────────────────

def save_feature_names(features: list):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(FEATURES_PATH, "w") as f:
        json.dump(features, f)


def load_feature_names() -> list:
    with open(FEATURES_PATH) as f:
        return json.load(f)


def load_cv_results() -> dict:
    """
    Load cross-validation results saved by train_models.py.
    Returns an empty dict if the file doesn't exist (backwards compat).
    """
    if CV_RESULTS_PATH.exists():
        with open(CV_RESULTS_PATH) as f:
            return json.load(f)
    return {}


def load_data_stats() -> dict:
    """
    Load dataset statistics saved by etl.py.
    Returns an empty dict if the file doesn't exist.
    """
    if DATA_STATS_PATH.exists():
        with open(DATA_STATS_PATH) as f:
            return json.load(f)
    return {}


def load_threshold_recommendations() -> dict:
    """
    Load per-model optimal threshold recommendations saved by evaluate.py.
    Returns an empty dict if the file doesn't exist.
    """
    if THRESHOLDS_PATH.exists():
        with open(THRESHOLDS_PATH) as f:
            return json.load(f)
    return {}


def load_model_metadata() -> dict:
    """
    Load model metadata (training time, CV scores, sizes) saved by
    train_models.py.  Returns an empty dict if not present.
    """
    if MODEL_METADATA_PATH.exists():
        with open(MODEL_METADATA_PATH) as f:
            return json.load(f)
    return {}


def load_eval_results() -> list:
    """Load evaluation results (metrics + curve data) saved by evaluate.py."""
    with open(EVAL_RESULTS_PATH) as f:
        return json.load(f)


def load_label_encoders() -> dict:
    """
    Load label-encoder mappings saved during ETL.
    Falls back to rebuilding from the CSV if the file is missing.
    """
    if LABEL_ENCODERS_PATH.exists():
        with open(LABEL_ENCODERS_PATH) as f:
            return json.load(f)

    # Fallback: rebuild from CSV (same logic as etl.py)
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder
    df = pd.read_csv(RAW_CSV)
    le_t = LabelEncoder().fit(df["TransactionType"].astype(str))
    le_l = LabelEncoder().fit(df["Location"].astype(str))
    maps = {
        "TransactionType": {c: int(i) for i, c in enumerate(le_t.classes_)},
        "Location":        {c: int(i) for i, c in enumerate(le_l.classes_)},
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(LABEL_ENCODERS_PATH, "w") as f:
        json.dump(maps, f)
    return maps


# ─────────────────────────────────────────────────────────────────────────────
# Risk / scoring helpers
# ─────────────────────────────────────────────────────────────────────────────

def risk_level(probability: float) -> str:
    """Qualitative risk label from a raw model probability (SMOTE-calibrated)."""
    if probability < 0.30:
        return "Low"
    elif probability < 0.65:
        return "Medium"
    else:
        return "High"


def risk_level_from_score(score: float) -> str:
    """Qualitative risk label from a 0-100 relative risk score."""
    if score < 40:
        return "Low"
    elif score < 60:
        return "Medium"
    else:
        return "High"


def compute_relative_risk_score(prob: float, smote_center: float = 0.50) -> float:
    """
    Convert a raw SMOTE-calibrated model probability to a 0-100 Relative
    Risk Score that is more intuitive for end-users.

    Because models are trained on a balanced (50/50 SMOTE) dataset the raw
    probability does not map to the real-world 1% fraud rate.  This function
    re-centres the probability around 0.50 and scales deviations to 0-100.
    """
    deviation = prob - smote_center
    return max(0.0, min(100.0, 50.0 + deviation * 100.0))


# ─────────────────────────────────────────────────────────────────────────────
# Display helpers
# ─────────────────────────────────────────────────────────────────────────────

def format_number(n: int) -> str:
    """Format integer with thousands separator."""
    return f"{n:,}"


def format_percent(p: float, decimals: int = 2) -> str:
    """Format a [0,1] ratio as a percentage string."""
    return f"{p * 100:.{decimals}f}%"


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")