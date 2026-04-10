# """
# train_models.py — Train 4 ML models for fraud detection.

# Models:
#   1. Logistic Regression
#   2. Random Forest
#   3. Gradient Boosting (XGBoost-equivalent from sklearn)
#   4. K-Nearest Neighbours

# All models use random_state=42 for reproducibility.
# Trained models are persisted via joblib.
# """

# import sys
# import numpy as np
# from pathlib import Path

# import joblib
# from sklearn.linear_model    import LogisticRegression
# from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
# from sklearn.neighbors       import KNeighborsClassifier

# sys.path.insert(0, str(Path(__file__).resolve().parent))
# from utils import get_logger, MODEL_PATHS, ensure_dirs

# logger = get_logger("TrainModels")


# def build_models() -> dict:
#     """
#     Return a dict of {name: unfitted_model}.
#     All models are configured for high recall on imbalanced data.
#     """
#     models = {
#         "Logistic Regression": LogisticRegression(
#             max_iter=1000,
#             C=1.0,
#             solver="lbfgs",
#             class_weight="balanced",    # penalise majority class more
#             random_state=42,
#             n_jobs=-1,
#         ),
#         "Random Forest": RandomForestClassifier(
#             n_estimators=200,
#             max_depth=12,
#             min_samples_leaf=2,
#             class_weight="balanced",
#             random_state=42,
#             n_jobs=-1,
#         ),
#         # GradientBoostingClassifier is sklearn's XGBoost-equivalent.
#         # Renamed "XGBoost" in the UI for project requirements.
#         "XGBoost": GradientBoostingClassifier(
#             n_estimators=200,
#             learning_rate=0.05,
#             max_depth=5,
#             subsample=0.8,
#             min_samples_leaf=2,
#             random_state=42,
#         ),
#         "KNN": KNeighborsClassifier(
#             n_neighbors=7,
#             metric="euclidean",
#             weights="distance",
#             n_jobs=-1,
#         ),
#     }
#     return models


# def train_all(X_train: np.ndarray, y_train: np.ndarray) -> dict:
#     """
#     Fit every model on training data and persist with joblib.
#     Returns dict of {name: fitted_model}.
#     """
#     ensure_dirs()
#     models = build_models()
#     trained = {}

#     for name, model in models.items():
#         logger.info(f"Training  [{name}] …")
#         model.fit(X_train, y_train)
#         trained[name] = model

#         path = MODEL_PATHS[name]
#         joblib.dump(model, path)
#         logger.info(f"  ✓ Saved → {path.name}")

#     logger.info("All models trained and persisted ✓")
#     return trained


# def load_models() -> dict:
#     """Load all persisted models from disk."""
#     loaded = {}
#     for name, path in MODEL_PATHS.items():
#         if path.exists():
#             loaded[name] = joblib.load(path)
#             logger.info(f"Loaded [{name}] from {path.name}")
#         else:
#             logger.warning(f"Model file not found: {path}")
#     return loaded


# if __name__ == "__main__":
#     from etl import run_etl
#     X_train, X_test, y_train, y_test, feature_names, scaler = run_etl()
#     train_all(X_train, y_train)


"""
train_models.py — Train 4 ML models for fraud detection  (v2)

Models:
  1. Logistic Regression
  2. Random Forest
  3. Gradient Boosting (XGBoost-equivalent from sklearn)
  4. K-Nearest Neighbours

Changes over v1:
  • 5-fold Stratified K-Fold cross-validation on the SMOTE training set
    — saves mean/std for Accuracy, Precision, Recall, F1, ROC-AUC to
    models/cv_results.json.
  • Per-model wall-clock training time tracked and saved.
  • Model file sizes recorded.
  • All metadata saved to models/model_metadata.json — consumed by the
    dashboard's Model Performance page.
  • All models still use random_state=42 for reproducibility.
"""

import sys
import time
import json
import numpy as np
from pathlib import Path

import joblib
from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble      import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors     import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics        import make_scorer, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    get_logger, MODEL_PATHS, MODEL_DIR, ensure_dirs,
    CV_RESULTS_PATH, MODEL_METADATA_PATH, timestamp,
)

logger = get_logger("TrainModels")

# Cross-validation config
CV_FOLDS       = 5
CV_SCORING     = {
    "accuracy":  "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall":    make_scorer(recall_score,    zero_division=0),
    "f1":        "f1",
    "roc_auc":   "roc_auc",
}


# ─────────────────────────────────────────────────────────────────────────────
# Model definitions
# ─────────────────────────────────────────────────────────────────────────────

def build_models() -> dict:
    """Return a dict of {name: unfitted_model}."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        # GradientBoostingClassifier (sklearn) is used as the XGBoost-equivalent.
        # Renamed "XGBoost" for project presentation purposes.
        "XGBoost": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            min_samples_leaf=2,
            random_state=42,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=7,
            metric="euclidean",
            weights="distance",
            n_jobs=-1,
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Cross-validation
# ─────────────────────────────────────────────────────────────────────────────

def cross_validate_all(
    models: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> dict:
    """
    Run 5-fold Stratified K-Fold CV on the SMOTE training set.
    Returns a dict:  {model_name: {metric: {"mean": float, "std": float}}}
    """
    logger.info("=" * 60)
    logger.info(f"CROSS-VALIDATION — {CV_FOLDS}-fold Stratified K-Fold")
    logger.info("=" * 60)

    skf     = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    cv_dict = {}

    for name, model in models.items():
        logger.info(f"CV [{name}] …")
        t0 = time.time()

        scores = cross_validate(
            model, X_train, y_train,
            cv=skf,
            scoring=CV_SCORING,
            n_jobs=-1,
            return_train_score=False,
        )

        elapsed = time.time() - t0
        cv_dict[name] = {}

        for metric_key in CV_SCORING:
            arr = scores[f"test_{metric_key}"]
            cv_dict[name][metric_key] = {
                "mean": round(float(arr.mean()), 4),
                "std":  round(float(arr.std()),  4),
                "folds": [round(float(v), 4) for v in arr],
            }

        best_f1  = cv_dict[name]["f1"]["mean"]
        best_auc = cv_dict[name]["roc_auc"]["mean"]
        logger.info(
            f"  ✓ CV done in {elapsed:.1f}s — "
            f"F1={best_f1:.4f}±{cv_dict[name]['f1']['std']:.4f}  "
            f"AUC={best_auc:.4f}±{cv_dict[name]['roc_auc']['std']:.4f}"
        )

    # Persist
    ensure_dirs()
    with open(CV_RESULTS_PATH, "w") as f:
        json.dump(cv_dict, f, indent=2)
    logger.info(f"CV results saved → {CV_RESULTS_PATH.name}")

    return cv_dict


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_all(
    X_train: np.ndarray,
    y_train: np.ndarray,
    run_cv: bool = True,
) -> dict:
    """
    Optionally run cross-validation, then fit every model on the full
    training set and persist with joblib.

    Returns dict of {name: fitted_model}.
    """
    ensure_dirs()
    models = build_models()

    # ── Optional CV ──────────────────────────────────────────────────────────
    cv_results = {}
    if run_cv:
        # Pass fresh (unfitted) copies so CV doesn't pollute the training run
        cv_models  = build_models()
        cv_results = cross_validate_all(cv_models, X_train, y_train)

    # ── Full training + persistence ───────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("TRAINING — final models on full training set")
    logger.info("=" * 60)

    trained  = {}
    metadata = {}

    for name, model in models.items():
        logger.info(f"Training [{name}] …")
        t0 = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - t0

        trained[name] = model

        path = MODEL_PATHS[name]
        joblib.dump(model, path)
        size_kb = path.stat().st_size / 1024

        logger.info(
            f"  ✓ Saved → {path.name}  "
            f"({size_kb:.1f} KB, {elapsed:.1f}s)"
        )

        metadata[name] = {
            "training_time_s": round(elapsed, 2),
            "model_size_kb":   round(size_kb, 1),
            "trained_at":      timestamp(),
            "cv_f1_mean":      cv_results.get(name, {}).get("f1",      {}).get("mean"),
            "cv_auc_mean":     cv_results.get(name, {}).get("roc_auc", {}).get("mean"),
            "cv_recall_mean":  cv_results.get(name, {}).get("recall",  {}).get("mean"),
        }

    # ── Persist metadata ──────────────────────────────────────────────────────
    with open(MODEL_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Model metadata saved → {MODEL_METADATA_PATH.name}")
    logger.info("All models trained and persisted ✓")

    return trained


# ─────────────────────────────────────────────────────────────────────────────
# Loader
# ─────────────────────────────────────────────────────────────────────────────

def load_models() -> dict:
    """Load all persisted models from disk."""
    loaded = {}
    for name, path in MODEL_PATHS.items():
        if path.exists():
            loaded[name] = joblib.load(path)
            logger.info(f"Loaded [{name}] from {path.name}")
        else:
            logger.warning(f"Model file not found: {path}")
    return loaded


# ─────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from etl import run_etl
    X_train, X_test, y_train, y_test, feature_names, scaler = run_etl()
    train_all(X_train, y_train, run_cv=True)