# """
# evaluate.py — Model evaluation for Credit Card Fraud Detection.

# Computes for each model:
#   • Accuracy, Precision, Recall, F1-score, ROC-AUC
#   • Confusion Matrix
#   • ROC curve (fpr, tpr, thresholds)
#   • Feature Importance (for RF and XGBoost/GB)

# Results are stored in:
#   • SQLite  model_performance table
#   • In-memory dict  (returned for dashboard use)
#   • PNG charts saved to models/ directory
# """

# import sys
# import json
# import sqlite3
# import numpy as np
# import pandas as pd
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import matplotlib.patches as mpatches
# from pathlib import Path
# from datetime import datetime

# from sklearn.metrics import (
#     accuracy_score, precision_score, recall_score,
#     f1_score, roc_auc_score, confusion_matrix, roc_curve
# )

# sys.path.insert(0, str(Path(__file__).resolve().parent))
# from utils import get_logger, DB_PATH, MODEL_DIR, timestamp

# logger = get_logger("Evaluate")

# # ── Colour palette ────────────────────────────────────────────────────────────
# PALETTE = {
#     "Logistic Regression": "#4C72B0",
#     "Random Forest":       "#55A868",
#     "XGBoost":             "#C44E52",
#     "KNN":                 "#8172B2",
# }


# # ─────────────────────────────────────────────────────────────────────────────
# # Per-model metrics
# # ─────────────────────────────────────────────────────────────────────────────

# def evaluate_model(name: str, model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
#     """Return a comprehensive metrics dict for one model."""
#     y_pred = model.predict(X_test)

#     # Probability scores (needed for ROC-AUC)
#     if hasattr(model, "predict_proba"):
#         y_prob = model.predict_proba(X_test)[:, 1]
#     elif hasattr(model, "decision_function"):
#         raw = model.decision_function(X_test)
#         y_prob = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
#     else:
#         y_prob = y_pred.astype(float)

#     acc  = accuracy_score(y_test, y_pred)
#     prec = precision_score(y_test, y_pred, zero_division=0)
#     rec  = recall_score(y_test, y_pred, zero_division=0)
#     f1   = f1_score(y_test, y_pred, zero_division=0)
#     auc  = roc_auc_score(y_test, y_prob)
#     cm   = confusion_matrix(y_test, y_pred).tolist()
#     fpr, tpr, _ = roc_curve(y_test, y_prob)

#     logger.info(
#         f"[{name}]  Acc={acc:.4f}  Prec={prec:.4f}  "
#         f"Recall={rec:.4f}  F1={f1:.4f}  AUC={auc:.4f}"
#     )

#     return {
#         "name":       name,
#         "accuracy":   round(acc,  4),
#         "precision":  round(prec, 4),
#         "recall":     round(rec,  4),
#         "f1_score":   round(f1,   4),
#         "roc_auc":    round(auc,  4),
#         "conf_matrix": cm,
#         "fpr":        fpr.tolist(),
#         "tpr":        tpr.tolist(),
#     }


# def evaluate_all(models: dict, X_test: np.ndarray, y_test: np.ndarray) -> list:
#     """Evaluate every model and return list of metric dicts."""
#     logger.info("=" * 60)
#     logger.info("EVALUATION — all models")
#     logger.info("=" * 60)
#     results = [evaluate_model(n, m, X_test, y_test) for n, m in models.items()]
#     return results


# # ─────────────────────────────────────────────────────────────────────────────
# # Persist to SQLite
# # ─────────────────────────────────────────────────────────────────────────────

# def save_metrics_to_db(results: list):
#     """Upsert model metrics into the model_performance SQLite table."""
#     conn = sqlite3.connect(DB_PATH)
#     try:
#         conn.execute("DELETE FROM model_performance")   # fresh run
#         for r in results:
#             conn.execute(
#                 """INSERT INTO model_performance
#                    (model_name, accuracy, precision_, recall, f1_score, roc_auc, trained_at)
#                    VALUES (?,?,?,?,?,?,?)""",
#                 (r["name"], r["accuracy"], r["precision"],
#                  r["recall"], r["f1_score"], r["roc_auc"], timestamp())
#             )
#         conn.commit()
#         logger.info("Metrics saved to SQLite 'model_performance' table ✓")
#     finally:
#         conn.close()


# # ─────────────────────────────────────────────────────────────────────────────
# # Charts
# # ─────────────────────────────────────────────────────────────────────────────

# def _style_ax(ax, title, xlabel="", ylabel=""):
#     ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
#     ax.set_xlabel(xlabel, fontsize=10)
#     ax.set_ylabel(ylabel, fontsize=10)
#     ax.spines["top"].set_visible(False)
#     ax.spines["right"].set_visible(False)
#     ax.tick_params(labelsize=9)


# def plot_roc_curves(results: list, save_path=None):
#     """Plot ROC curves for all models on a single axis."""
#     fig, ax = plt.subplots(figsize=(7, 6))
#     fig.patch.set_facecolor("#0F1117")
#     ax.set_facecolor("#0F1117")

#     for r in results:
#         color = PALETTE.get(r["name"], "#aaaaaa")
#         ax.plot(r["fpr"], r["tpr"], color=color, lw=2.2,
#                 label=f"{r['name']} (AUC={r['roc_auc']:.3f})")

#     ax.plot([0, 1], [0, 1], "w--", lw=1, label="Random classifier")
#     ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
#     ax.set_xlabel("False Positive Rate", color="white", fontsize=10)
#     ax.set_ylabel("True Positive Rate", color="white", fontsize=10)
#     ax.set_title("ROC Curve — All Models", color="white", fontsize=13, fontweight="bold")
#     ax.tick_params(colors="white")
#     for spine in ax.spines.values():
#         spine.set_edgecolor("#444")
#     legend = ax.legend(loc="lower right", fontsize=9,
#                        facecolor="#1E2127", edgecolor="#444", labelcolor="white")
#     plt.tight_layout()

#     out = save_path or MODEL_DIR / "roc_curves.png"
#     plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
#     plt.close()
#     logger.info(f"ROC curve saved → {out}")
#     return str(out)


# def plot_f1_comparison(results: list, save_path=None):
#     """Bar chart comparing F1-scores across models."""
#     names  = [r["name"] for r in results]
#     f1s    = [r["f1_score"] for r in results]
#     colors = [PALETTE.get(n, "#aaa") for n in names]

#     fig, ax = plt.subplots(figsize=(7, 5))
#     fig.patch.set_facecolor("#0F1117")
#     ax.set_facecolor("#0F1117")

#     bars = ax.bar(names, f1s, color=colors, edgecolor="#333", width=0.55)
#     for bar, val in zip(bars, f1s):
#         ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
#                 f"{val:.3f}", ha="center", va="bottom", color="white", fontsize=10)

#     ax.set_ylim(0, 1.05)
#     ax.set_ylabel("F1 Score", color="white", fontsize=10)
#     ax.set_title("F1 Score Comparison", color="white", fontsize=13, fontweight="bold")
#     ax.tick_params(colors="white")
#     ax.tick_params(axis="x", labelrotation=10)
#     for spine in ax.spines.values():
#         spine.set_edgecolor("#444")
#     plt.tight_layout()

#     out = save_path or MODEL_DIR / "f1_comparison.png"
#     plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
#     plt.close()
#     logger.info(f"F1 chart saved → {out}")
#     return str(out)


# def plot_feature_importance(models: dict, feature_names: list, save_path=None):
#     """Horizontal bar charts for RF and XGBoost feature importances."""
#     targets = {k: v for k, v in models.items()
#                if k in ("Random Forest", "XGBoost") and hasattr(v, "feature_importances_")}

#     if not targets:
#         logger.warning("No feature_importances_ found on models.")
#         return None

#     fig, axes = plt.subplots(1, len(targets), figsize=(7 * len(targets), 6))
#     fig.patch.set_facecolor("#0F1117")
#     if len(targets) == 1:
#         axes = [axes]

#     for ax, (name, model) in zip(axes, targets.items()):
#         ax.set_facecolor("#0F1117")
#         imp = model.feature_importances_
#         idx = np.argsort(imp)[::-1][:10]      # top-10
#         feat = [feature_names[i] for i in idx]
#         vals = imp[idx]

#         color = PALETTE.get(name, "#aaa")
#         ax.barh(feat[::-1], vals[::-1], color=color, edgecolor="#333")
#         ax.set_xlabel("Importance", color="white", fontsize=10)
#         ax.set_title(f"{name}\nFeature Importance", color="white",
#                      fontsize=12, fontweight="bold")
#         ax.tick_params(colors="white")
#         for spine in ax.spines.values():
#             spine.set_edgecolor("#444")

#     plt.tight_layout()
#     out = save_path or MODEL_DIR / "feature_importance.png"
#     plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
#     plt.close()
#     logger.info(f"Feature importance chart saved → {out}")
#     return str(out)


# def plot_confusion_matrices(models: dict, X_test: np.ndarray, y_test: np.ndarray,
#                              save_path=None):
#     """Plot confusion matrix heatmaps for all models."""
#     n = len(models)
#     fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
#     fig.patch.set_facecolor("#0F1117")
#     if n == 1:
#         axes = [axes]

#     for ax, (name, model) in zip(axes, models.items()):
#         ax.set_facecolor("#1E2127")
#         y_pred = model.predict(X_test)
#         cm = confusion_matrix(y_test, y_pred)
#         im = ax.imshow(cm, cmap="Blues", aspect="auto")

#         for i in range(cm.shape[0]):
#             for j in range(cm.shape[1]):
#                 ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
#                         color="white" if cm[i,j] < cm.max()/2 else "black",
#                         fontsize=12, fontweight="bold")

#         ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
#         ax.set_xticklabels(["Not Fraud", "Fraud"], color="white", fontsize=9)
#         ax.set_yticklabels(["Not Fraud", "Fraud"], color="white", fontsize=9, rotation=90, va="center")
#         ax.set_xlabel("Predicted", color="white", fontsize=9)
#         ax.set_ylabel("Actual", color="white", fontsize=9)
#         ax.set_title(name, color="white", fontsize=11, fontweight="bold")

#     plt.suptitle("Confusion Matrices", color="white", fontsize=14, fontweight="bold", y=1.02)
#     plt.tight_layout()
#     out = save_path or MODEL_DIR / "confusion_matrices.png"
#     plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
#     plt.close()
#     logger.info(f"Confusion matrices saved → {out}")
#     return str(out)


# def plot_class_imbalance(y_raw: np.ndarray, y_smote: np.ndarray, save_path=None):
#     """Before / After SMOTE class distribution."""
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
#     fig.patch.set_facecolor("#0F1117")

#     for ax, y, title in [(ax1, y_raw, "Before SMOTE"), (ax2, y_smote, "After SMOTE")]:
#         ax.set_facecolor("#1E2127")
#         vals, counts = np.unique(y, return_counts=True)
#         labels = ["Not Fraud", "Fraud"]
#         colors = ["#4C72B0", "#C44E52"]
#         wedges, texts, autotexts = ax.pie(
#             counts, labels=labels, colors=colors,
#             autopct="%1.1f%%", startangle=90,
#             textprops={"color": "white", "fontsize": 10},
#         )
#         for at in autotexts:
#             at.set_color("white")
#         ax.set_title(title, color="white", fontsize=12, fontweight="bold")

#     plt.tight_layout()
#     out = save_path or MODEL_DIR / "class_imbalance.png"
#     plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
#     plt.close()
#     logger.info(f"Class imbalance chart saved → {out}")
#     return str(out)


# # ─────────────────────────────────────────────────────────────────────────────
# # Save eval_results.json  (used by app.py / Streamlit dashboard)
# # ─────────────────────────────────────────────────────────────────────────────

# def save_eval_results(results: list):
#     """
#     Persist evaluation results to models/eval_results.json.

#     BUG-FIX: This file is required by app.py (load_eval_results()).
#     Previously run_evaluation() returned results but never wrote this file,
#     causing FileNotFoundError when the dashboard tried to load it.
#     """
#     out_path = MODEL_DIR / "eval_results.json"
#     MODEL_DIR.mkdir(parents=True, exist_ok=True)

#     # fpr/tpr arrays are already plain Python lists (via .tolist()) so
#     # json.dump handles them directly — no custom encoder needed.
#     with open(out_path, "w", encoding="utf-8") as f:
#         json.dump(results, f, indent=2)

#     logger.info(f"eval_results.json saved → {out_path}")


# # ─────────────────────────────────────────────────────────────────────────────
# # Entrypoint
# # ─────────────────────────────────────────────────────────────────────────────

# def run_evaluation(models: dict, X_test: np.ndarray, y_test: np.ndarray,
#                    feature_names: list, y_raw=None, y_smote=None) -> list:
#     """
#     Full evaluation pipeline:
#       1. Compute metrics for every model
#       2. Save metrics to SQLite (model_performance table)
#       3. Save metrics to eval_results.json  ← required by app.py
#       4. Generate and save all charts (ROC, F1, confusion matrices,
#          feature importance, class imbalance)
#     """
#     results = evaluate_all(models, X_test, y_test)
#     save_metrics_to_db(results)
#     save_eval_results(results)          # ← FIX: was missing, caused FileNotFoundError
#     plot_roc_curves(results)
#     plot_f1_comparison(results)
#     plot_feature_importance(models, feature_names)
#     plot_confusion_matrices(models, X_test, y_test)
#     if y_raw is not None and y_smote is not None:
#         plot_class_imbalance(y_raw, y_smote)
#     return results


# if __name__ == "__main__":
#     """
#     Run this file directly to regenerate eval_results.json and all charts:
#         python src/evaluate.py
#     Requires that ETL and model training have already been completed:
#         python src/etl.py
#         python src/train_models.py
#     """
#     import joblib
#     from train_models import load_models
#     from utils import load_feature_names

#     # ── Load test split (saved by etl.py → load()) ───────────────────────────
#     splits_path = MODEL_DIR / "splits.pkl"
#     if not splits_path.exists():
#         raise FileNotFoundError(
#             f"splits.pkl not found at {splits_path}\n"
#             "Please run the ETL pipeline first:  python src/etl.py"
#         )
#     X_train, X_test, y_train, y_test = joblib.load(splits_path)

#     # ── Load feature names (saved by etl.py → load()) ────────────────────────
#     feature_names = load_feature_names()

#     # ── Load trained models (saved by train_models.py) ───────────────────────
#     models = load_models()

#     # ── Load SMOTE arrays for imbalance chart (saved by etl.py → load()) ─────
#     y_raw_path   = MODEL_DIR / "y_raw.npy"
#     y_smote_path = MODEL_DIR / "y_smote.npy"
#     y_raw   = np.load(y_raw_path)   if y_raw_path.exists()   else None
#     y_smote = np.load(y_smote_path) if y_smote_path.exists() else None

#     results = run_evaluation(models, X_test, y_test, feature_names, y_raw, y_smote)

#     logger.info("=" * 60)
#     logger.info("EVALUATION COMPLETE — Summary")
#     logger.info("=" * 60)
#     for r in results:
#         logger.info(
#             f"  {r['name']:22s}  AUC={r['roc_auc']:.4f}  "
#             f"Recall={r['recall']:.4f}  F1={r['f1_score']:.4f}"
#         )

"""
evaluate.py — Model evaluation for Credit Card Fraud Detection  (v2)

New in v2:
  • Additional metrics per model:
      - PR-AUC (Precision-Recall AUC) — more informative for imbalanced data
      - MCC   (Matthews Correlation Coefficient) — balanced single metric
      - Brier Score — probability calibration quality (lower = better)
      - Optimal threshold  (maximises F1 on test set)
  • New charts:
      - plot_precision_recall_curves()  — PR curves for all models
      - plot_threshold_analysis()       — F1 / Precision / Recall vs threshold
        for the best model
  • save_threshold_recommendations()   — persists per-model optimal thresholds
    to models/threshold_recommendations.json
  • Updated model_performance SQLite table to store new columns
  • eval_results.json now includes pr_curve, optimal_threshold, mcc, brier_score
"""

import sys
import json
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve,
    average_precision_score, precision_recall_curve,
    matthews_corrcoef, brier_score_loss,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    get_logger, DB_PATH, MODEL_DIR, THRESHOLDS_PATH, EVAL_RESULTS_PATH,
    timestamp, PALETTE,
)

logger = get_logger("Evaluate")


# ─────────────────────────────────────────────────────────────────────────────
# Per-model metrics
# ─────────────────────────────────────────────────────────────────────────────

def _get_probabilities(model, X_test: np.ndarray) -> np.ndarray:
    """Return calibrated probabilities regardless of model type."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)[:, 1]
    if hasattr(model, "decision_function"):
        raw = model.decision_function(X_test)
        return (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
    return model.predict(X_test).astype(float)


def _find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Find the decision threshold that maximises F1 on the test set.
    Searches over the unique predicted probabilities.
    """
    thresholds = np.unique(y_prob)
    best_thresh, best_f1 = 0.5, 0.0
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t
    return float(round(best_thresh, 4))


def evaluate_model(
    name: str,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Return a comprehensive metrics dict for one model."""
    y_prob = _get_probabilities(model, X_test)
    y_pred = model.predict(X_test)

    # Standard metrics
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob)
    cm   = confusion_matrix(y_test, y_pred).tolist()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    # ── New v2 metrics ────────────────────────────────────────────────────────

    # PR-AUC (Average Precision) — summary statistic for the PR curve
    pr_auc = average_precision_score(y_test, y_prob)

    # Precision-Recall curve data
    pr_prec, pr_rec, pr_thresh = precision_recall_curve(y_test, y_prob)

    # MCC — ranges from -1 to +1, balanced for imbalanced datasets
    mcc = matthews_corrcoef(y_test, y_pred)

    # Brier Score — mean squared error of probability predictions (0=best, 1=worst)
    brier = brier_score_loss(y_test, y_prob)

    # Optimal threshold (F1-maximising)
    opt_thresh = _find_optimal_threshold(y_test, y_prob)
    y_pred_opt = (y_prob >= opt_thresh).astype(int)
    f1_opt     = f1_score(y_test, y_pred_opt, zero_division=0)
    prec_opt   = precision_score(y_test, y_pred_opt, zero_division=0)
    rec_opt    = recall_score(y_test, y_pred_opt, zero_division=0)

    # Threshold sweep data for the threshold-analysis chart (100 points)
    thresh_range  = np.linspace(0.01, 0.99, 100)
    thresh_f1     = []
    thresh_prec   = []
    thresh_rec    = []
    for t in thresh_range:
        yp = (y_prob >= t).astype(int)
        thresh_f1.append(round(float(f1_score(y_test, yp, zero_division=0)), 4))
        thresh_prec.append(round(float(precision_score(y_test, yp, zero_division=0)), 4))
        thresh_rec.append(round(float(recall_score(y_test, yp, zero_division=0)), 4))

    logger.info(
        f"[{name}]  "
        f"Acc={acc:.4f}  Prec={prec:.4f}  Recall={rec:.4f}  "
        f"F1={f1:.4f}  AUC={auc:.4f}  PR-AUC={pr_auc:.4f}  "
        f"MCC={mcc:.4f}  Brier={brier:.4f}  "
        f"OptThresh={opt_thresh:.4f}"
    )

    return {
        "name":       name,
        # Standard metrics (default threshold = 0.5)
        "accuracy":   round(acc,    4),
        "precision":  round(prec,   4),
        "recall":     round(rec,    4),
        "f1_score":   round(f1,     4),
        "roc_auc":    round(auc,    4),
        # New v2 metrics
        "pr_auc":     round(pr_auc, 4),
        "mcc":        round(mcc,    4),
        "brier_score": round(brier, 4),
        # Optimal threshold
        "optimal_threshold": opt_thresh,
        "f1_at_optimal":     round(f1_opt,   4),
        "prec_at_optimal":   round(prec_opt, 4),
        "rec_at_optimal":    round(rec_opt,  4),
        # Curve data
        "conf_matrix":    cm,
        "fpr":            fpr.tolist(),
        "tpr":            tpr.tolist(),
        "pr_precision":   pr_prec.tolist(),
        "pr_recall":      pr_rec.tolist(),
        # Threshold sweep
        "thresh_range":   thresh_range.tolist(),
        "thresh_f1":      thresh_f1,
        "thresh_prec":    thresh_prec,
        "thresh_rec":     thresh_rec,
    }


def evaluate_all(
    models: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> list:
    logger.info("=" * 60)
    logger.info("EVALUATION — all models")
    logger.info("=" * 60)
    return [evaluate_model(n, m, X_test, y_test) for n, m in models.items()]


# ─────────────────────────────────────────────────────────────────────────────
# Persist to SQLite
# ─────────────────────────────────────────────────────────────────────────────

def save_metrics_to_db(results: list):
    """Upsert model metrics into the model_performance SQLite table."""
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("DELETE FROM model_performance")
        for r in results:
            conn.execute(
                """INSERT INTO model_performance
                   (model_name, accuracy, precision_, recall, f1_score,
                    roc_auc, pr_auc, mcc, brier_score, trained_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    r["name"], r["accuracy"], r["precision"],
                    r["recall"], r["f1_score"], r["roc_auc"],
                    r.get("pr_auc"), r.get("mcc"), r.get("brier_score"),
                    timestamp(),
                ),
            )
        conn.commit()
        logger.info("Metrics saved to SQLite 'model_performance' table ✓")
    finally:
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Save eval_results.json
# ─────────────────────────────────────────────────────────────────────────────

def save_eval_results(results: list):
    """Persist full evaluation results (metrics + curve data) to JSON."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"eval_results.json saved → {EVAL_RESULTS_PATH.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Save threshold recommendations
# ─────────────────────────────────────────────────────────────────────────────

def save_threshold_recommendations(results: list):
    """
    Save per-model optimal thresholds and the associated metrics to
    models/threshold_recommendations.json.
    """
    recs = {}
    for r in results:
        recs[r["name"]] = {
            "optimal_threshold": r["optimal_threshold"],
            "f1_at_optimal":     r["f1_at_optimal"],
            "prec_at_optimal":   r["prec_at_optimal"],
            "rec_at_optimal":    r["rec_at_optimal"],
        }
    with open(THRESHOLDS_PATH, "w") as f:
        json.dump(recs, f, indent=2)
    logger.info(f"Threshold recommendations saved → {THRESHOLDS_PATH.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart helpers
# ─────────────────────────────────────────────────────────────────────────────

_BG   = "#0F1117"
_CARD = "#1E2127"
_W    = "white"


def _dark_fig(w=7, h=6):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_BG)
    return fig, ax


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, color=_W, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel, color=_W, fontsize=10)
    ax.set_ylabel(ylabel, color=_W, fontsize=10)
    ax.tick_params(colors=_W)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")


def plot_roc_curves(results: list, save_path=None):
    """ROC curves for all models on a single axis."""
    fig, ax = _dark_fig()
    for r in results:
        color = PALETTE.get(r["name"], "#aaa")
        ax.plot(r["fpr"], r["tpr"], color=color, lw=2.2,
                label=f"{r['name']}  AUC={r['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "w--", lw=1, label="Random classifier")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    _style(ax, "ROC Curve — All Models", "False Positive Rate", "True Positive Rate")
    ax.legend(loc="lower right", fontsize=9, facecolor=_CARD,
              edgecolor="#444", labelcolor=_W)
    plt.tight_layout()
    out = save_path or MODEL_DIR / "roc_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close()
    logger.info(f"ROC curves saved → {out}")
    return str(out)


def plot_precision_recall_curves(results: list, save_path=None):
    """Precision-Recall curves for all models — more informative for imbalanced data."""
    fig, ax = _dark_fig()
    for r in results:
        color = PALETTE.get(r["name"], "#aaa")
        ax.plot(
            r["pr_recall"], r["pr_precision"],
            color=color, lw=2.2,
            label=f"{r['name']}  PR-AUC={r['pr_auc']:.3f}",
        )
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.axhline(y=0.5, color="white", linestyle="--", lw=1, alpha=0.4,
               label="Baseline (50%)")
    _style(ax, "Precision-Recall Curve — All Models", "Recall", "Precision")
    ax.legend(loc="upper right", fontsize=9, facecolor=_CARD,
              edgecolor="#444", labelcolor=_W)
    plt.tight_layout()
    out = save_path or MODEL_DIR / "pr_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close()
    logger.info(f"PR curves saved → {out}")
    return str(out)


def plot_threshold_analysis(results: list, save_path=None):
    """
    For each model: F1, Precision, and Recall vs decision threshold.
    Vertical dashed line marks the optimal (F1-maximising) threshold.
    """
    n    = len(results)
    cols = min(2, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 5 * rows))
    fig.patch.set_facecolor(_BG)
    axes_flat = np.array(axes).flatten() if n > 1 else [axes]

    for ax, r in zip(axes_flat, results):
        ax.set_facecolor(_CARD)
        t = r["thresh_range"]
        ax.plot(t, r["thresh_f1"],   color="#55A868", lw=2,   label="F1")
        ax.plot(t, r["thresh_prec"], color="#4C72B0", lw=1.8, label="Precision")
        ax.plot(t, r["thresh_rec"],  color="#C44E52", lw=1.8, label="Recall")
        ax.axvline(r["optimal_threshold"], color="#F0A500", lw=1.5, linestyle="--",
                   label=f"Optimal={r['optimal_threshold']:.3f}")
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
        _style(ax, r["name"], "Threshold", "Score")
        ax.legend(fontsize=8, facecolor=_BG, edgecolor="#444", labelcolor=_W)

    # Hide unused axes
    for ax in axes_flat[n:]:
        ax.set_visible(False)

    plt.suptitle("Threshold Analysis — F1 / Precision / Recall vs Decision Threshold",
                 color=_W, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = save_path or MODEL_DIR / "threshold_analysis.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close()
    logger.info(f"Threshold analysis chart saved → {out}")
    return str(out)


def plot_f1_comparison(results: list, save_path=None):
    """Grouped bar chart: default-threshold F1 vs optimal-threshold F1."""
    names   = [r["name"] for r in results]
    f1_def  = [r["f1_score"]     for r in results]
    f1_opt  = [r["f1_at_optimal"] for r in results]
    x       = np.arange(len(names))
    width   = 0.35

    fig, ax = _dark_fig(8, 5)
    b1 = ax.bar(x - width/2, f1_def, width, label="F1 @ 0.50 threshold",
                color="#4C72B0", edgecolor="#333")
    b2 = ax.bar(x + width/2, f1_opt, width, label="F1 @ optimal threshold",
                color="#55A868", edgecolor="#333")

    for bar, val in zip(list(b1) + list(b2), f1_def + f1_opt):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", color=_W, fontsize=9)

    ax.set_xticks(x); ax.set_xticklabels(names, color=_W, rotation=10, fontsize=9)
    ax.set_ylim(0, 1.12)
    _style(ax, "F1 Score — Default vs Optimal Threshold", "", "F1 Score")
    ax.legend(fontsize=9, facecolor=_CARD, edgecolor="#444", labelcolor=_W)
    plt.tight_layout()
    out = save_path or MODEL_DIR / "f1_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close()
    logger.info(f"F1 comparison saved → {out}")
    return str(out)


def plot_feature_importance(models: dict, feature_names: list, save_path=None):
    """Horizontal bar charts for RF and XGBoost feature importances."""
    targets = {
        k: v for k, v in models.items()
        if k in ("Random Forest", "XGBoost") and hasattr(v, "feature_importances_")
    }
    if not targets:
        logger.warning("No feature_importances_ found on models.")
        return None

    n    = len(targets)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
    fig.patch.set_facecolor(_BG)
    if n == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, targets.items()):
        ax.set_facecolor(_BG)
        imp = model.feature_importances_
        idx = np.argsort(imp)[::-1][:10]
        feat = [feature_names[i] for i in idx]
        vals = imp[idx]
        color = PALETTE.get(name, "#aaa")
        ax.barh(feat[::-1], vals[::-1], color=color, edgecolor="#333")
        _style(ax, f"{name}\nFeature Importance", "Importance")
        ax.tick_params(colors=_W)

    plt.tight_layout()
    out = save_path or MODEL_DIR / "feature_importance.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close()
    logger.info(f"Feature importance chart saved → {out}")
    return str(out)


def plot_confusion_matrices(models: dict, X_test: np.ndarray, y_test: np.ndarray,
                            save_path=None):
    """Confusion matrix heatmaps for all models in a single figure."""
    n    = len(models)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    fig.patch.set_facecolor(_BG)
    if n == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, models.items()):
        ax.set_facecolor(_CARD)
        cm = confusion_matrix(y_test, model.predict(X_test))
        ax.imshow(cm, cmap="Blues", aspect="auto")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                        color=_W if cm[i,j] < cm.max()/2 else "black",
                        fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Not Fraud", "Fraud"], color=_W, fontsize=9)
        ax.set_yticklabels(["Not Fraud", "Fraud"], color=_W, fontsize=9,
                           rotation=90, va="center")
        ax.set_xlabel("Predicted", color=_W, fontsize=9)
        ax.set_ylabel("Actual",    color=_W, fontsize=9)
        ax.set_title(name, color=_W, fontsize=11, fontweight="bold")

    plt.suptitle("Confusion Matrices", color=_W, fontsize=14,
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    out = save_path or MODEL_DIR / "confusion_matrices.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close()
    logger.info(f"Confusion matrices saved → {out}")
    return str(out)


def plot_class_imbalance(y_raw: np.ndarray, y_smote: np.ndarray, save_path=None):
    """Before / After SMOTE class-distribution pie charts."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    fig.patch.set_facecolor(_BG)
    for ax, y, title in [(ax1, y_raw, "Before SMOTE"), (ax2, y_smote, "After SMOTE")]:
        ax.set_facecolor(_CARD)
        _, counts = np.unique(y, return_counts=True)
        ax.pie(
            counts,
            labels=["Not Fraud", "Fraud"],
            colors=["#4C72B0", "#C44E52"],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"color": _W, "fontsize": 10},
        )
        ax.set_title(title, color=_W, fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = save_path or MODEL_DIR / "class_imbalance.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close()
    logger.info(f"Class imbalance chart saved → {out}")
    return str(out)


def plot_metrics_radar(results: list, save_path=None):
    """
    Radar / spider chart comparing all models across 5 key metrics.
    Each axis is normalised to [0, 1].
    """
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    labels  = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    N       = len(metrics)
    angles  = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig = plt.figure(figsize=(7, 7))
    fig.patch.set_facecolor(_BG)
    ax  = fig.add_subplot(111, polar=True)
    ax.set_facecolor(_BG)
    ax.spines["polar"].set_color("#444")

    for r in results:
        vals   = [r[m] for m in metrics]
        vals  += vals[:1]
        color  = PALETTE.get(r["name"], "#aaa")
        ax.plot(angles, vals, "o-", color=color, lw=2, label=r["name"])
        ax.fill(angles, vals, alpha=0.08, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, color=_W, fontsize=10)
    ax.set_ylim(0, 1)
    ax.yaxis.set_tick_params(labelcolor="#666")
    ax.grid(color="#444", linewidth=0.5)
    ax.set_title("Model Comparison — Radar Chart",
                 color=_W, fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1),
              fontsize=9, facecolor=_CARD, edgecolor="#444", labelcolor=_W)
    plt.tight_layout()
    out = save_path or MODEL_DIR / "radar_chart.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close()
    logger.info(f"Radar chart saved → {out}")
    return str(out)


# ─────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(
    models: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
    y_raw=None,
    y_smote=None,
) -> list:
    """
    Full evaluation pipeline:
      1. Compute all metrics for every model
      2. Save metrics to SQLite
      3. Save eval_results.json  (required by app.py)
      4. Save threshold_recommendations.json
      5. Generate all charts
    """
    results = evaluate_all(models, X_test, y_test)
    save_metrics_to_db(results)
    save_eval_results(results)
    save_threshold_recommendations(results)

    plot_roc_curves(results)
    plot_precision_recall_curves(results)          # NEW
    plot_f1_comparison(results)
    plot_threshold_analysis(results)               # NEW
    plot_metrics_radar(results)                    # NEW
    plot_feature_importance(models, feature_names)
    plot_confusion_matrices(models, X_test, y_test)
    if y_raw is not None and y_smote is not None:
        plot_class_imbalance(y_raw, y_smote)

    return results


if __name__ == "__main__":
    import joblib
    from train_models import load_models
    from utils import load_feature_names, SPLITS_PATH, MODEL_DIR

    splits_path = SPLITS_PATH
    if not splits_path.exists():
        raise FileNotFoundError(
            f"splits.pkl not found.  Please run:  python src/etl.py"
        )
    X_train, X_test, y_train, y_test = joblib.load(splits_path)
    feature_names = load_feature_names()
    models        = load_models()

    y_raw_path   = MODEL_DIR / "y_raw.npy"
    y_smote_path = MODEL_DIR / "y_smote.npy"
    y_raw   = np.load(y_raw_path)   if y_raw_path.exists()   else None
    y_smote = np.load(y_smote_path) if y_smote_path.exists() else None

    results = run_evaluation(models, X_test, y_test, feature_names, y_raw, y_smote)

    logger.info("=" * 60)
    logger.info("EVALUATION COMPLETE — Summary")
    logger.info("=" * 60)
    for r in results:
        logger.info(
            f"  {r['name']:22s}  "
            f"AUC={r['roc_auc']:.4f}  "
            f"PR-AUC={r['pr_auc']:.4f}  "
            f"Recall={r['recall']:.4f}  "
            f"F1={r['f1_score']:.4f}  "
            f"MCC={r['mcc']:.4f}"
        )