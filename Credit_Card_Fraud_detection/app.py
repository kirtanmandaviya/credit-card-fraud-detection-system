"""
app.py — Streamlit Multi-Page Dashboard  (v2)
Credit Card Fraud Detection System

Pages:
  1.  🏠  Project Overview
  2.  ⚙️  ETL Process
  3.  📊  Model Performance      (new: PR-AUC, MCC, Brier, radar chart)
  4.  🌲  Feature Importance
  5.  🎯  Threshold Tuning       ← NEW
  6.  📦  Batch Prediction        ← NEW
  7.  🔍  Live Prediction         (enhanced)
  8.  📈  Transaction Analytics   ← NEW

Run with:   streamlit run app.py
"""

import sys
import io
import json
import sqlite3
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from utils import (
    DB_PATH, MODEL_DIR, MODEL_PATHS, SCALER_PATH,
    risk_level, load_feature_names, compute_relative_risk_score,
    load_cv_results, load_data_stats, load_threshold_recommendations,
    load_model_metadata, load_eval_results as _load_eval_results,
    load_label_encoders, PALETTE, format_number, format_percent,
)

# ── Streamlit ─────────────────────────────────────────────────────────────────
try:
    import streamlit as st
except ImportError:
    print("Streamlit not installed.  Run:  pip install streamlit")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Page config + global CSS
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Fraud Detection Pro",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  /* ── Layout ── */
  .main { background-color: #0F1117; }
  section[data-testid="stSidebar"] { background: #161B22; }

  /* ── Metric cards ── */
  .kpi-card {
    background: linear-gradient(135deg, #1E2127 0%, #2D3139 100%);
    border-radius: 12px; padding: 20px 24px; margin: 6px 0;
    border-left: 4px solid #4C72B0;
  }
  .kpi-card.green  { border-left-color: #55A868; }
  .kpi-card.red    { border-left-color: #C44E52; }
  .kpi-card.purple { border-left-color: #8172B2; }
  .kpi-card.yellow { border-left-color: #F0A500; }
  .kpi-value { font-size: 2rem; font-weight: 700; color: #E0E0E0; margin: 0; }
  .kpi-label { font-size: 0.82rem; color: #888; margin-top: 4px; }
  .kpi-delta { font-size: 0.85rem; color: #55A868; margin-top: 2px; }

  /* ── Risk badges ── */
  .risk-low    { color: #55A868; font-weight: 700; font-size: 1.5rem; }
  .risk-medium { color: #F0A500; font-weight: 700; font-size: 1.5rem; }
  .risk-high   { color: #C44E52; font-weight: 700; font-size: 1.5rem; }

  /* ── Info chip ── */
  .chip {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 0.78rem; font-weight: 600; margin: 2px;
  }
  .chip-blue   { background:#1a2a4a; color:#4C72B0; }
  .chip-green  { background:#1a3a2a; color:#55A868; }
  .chip-red    { background:#3a1a1a; color:#C44E52; }
  .chip-purple { background:#2a1a3a; color:#8172B2; }

  /* ── Table tweaks ── */
  .stDataFrame { background:#1E2127; }
  div[data-testid="stMetric"] label { color: #aaa !important; }

  /* ── Headings ── */
  h1, h2, h3 { color: #E0E0E0 !important; }

  /* ── Divider ── */
  hr { border-color: #333; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar navigation
# ─────────────────────────────────────────────────────────────────────────────

PAGES = [
    "🏠  Project Overview",
    "⚙️  ETL Process",
    "📊  Model Performance",
    "🌲  Feature Importance",
    "🎯  Threshold Tuning",
    "📦  Batch Prediction",
    "🔍  Live Prediction",
    "📈  Transaction Analytics",
]

with st.sidebar:
    st.markdown("## 🔍 Fraud Detection")
    st.markdown("**v2.0 — Production Grade**")
    st.markdown("---")
    page = st.radio("Navigate", PAGES, index=0)
    st.markdown("---")
    st.caption(
        "Credit Card Fraud Detection System\n"
        "4 ML Models · SMOTE · 100K Transactions"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Cached data loaders
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def load_eval():
    try:
        return _load_eval_results()
    except FileNotFoundError:
        return []


@st.cache_data
def load_db_data():
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql("SELECT * FROM transactions LIMIT 5000", conn)
    perf = pd.read_sql("SELECT * FROM model_performance", conn)
    conn.close()
    return df, perf


@st.cache_resource
def load_all_models():
    return {
        name: joblib.load(path)
        for name, path in MODEL_PATHS.items()
        if path.exists()
    }


@st.cache_resource
def load_scaler():
    return joblib.load(SCALER_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# Matplotlib helpers
# ─────────────────────────────────────────────────────────────────────────────

_BG   = "#0F1117"
_CARD = "#1E2127"
_W    = "white"


def _fig_to_img(fig) -> bytes:
    """Render a matplotlib figure to PNG bytes for st.image()."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _dark_fig(w=7, h=4.5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_CARD)
    return fig, ax


def _style(ax, title="", xlabel="", ylabel=""):
    if title:
        ax.set_title(title, color=_W, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, color=_W, fontsize=9)
    ax.set_ylabel(ylabel, color=_W, fontsize=9)
    ax.tick_params(colors=_W, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")


# ─────────────────────────────────────────────────────────────────────────────
# Shared KPI card renderer
# ─────────────────────────────────────────────────────────────────────────────

def kpi(label: str, value: str, color: str = "", delta: str = ""):
    cls = f"kpi-card {color}"
    delta_html = f'<p class="kpi-delta">{delta}</p>' if delta else ""
    st.markdown(
        f'<div class="{cls}">'
        f'<p class="kpi-value">{value}</p>'
        f'<p class="kpi-label">{label}</p>'
        f'{delta_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — Project Overview
# ─────────────────────────────────────────────────────────────────────────────

if page == PAGES[0]:
    st.title("🔍 Credit Card Fraud Detection System")
    st.markdown("### Production-Grade ML Pipeline · 4 Models · SMOTE · Real-Time Prediction")
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Total Transactions",   "100,000",  "blue")
    with c2: kpi("Fraud Transactions",   "1,000",    "red",    "1% of all transactions")
    with c3: kpi("Models Trained",       "4",        "green",  "LR · RF · XGB · KNN")
    with c4: kpi("After SMOTE",          "198,000",  "purple", "50/50 balanced training")

    st.markdown("---")
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.subheader("📋 Problem Statement")
        st.markdown("""
        Credit card fraud costs the global economy **over \$32 billion annually**.
        Traditional rule-based systems fail against evolving fraud patterns.

        This system uses **supervised machine learning** to:
        - Detect fraudulent transactions with high recall (minimise missed fraud)
        - Handle severe **class imbalance** (1% fraud) via custom SMOTE
        - Compare **4 algorithms** across 8 evaluation metrics
        - Support **real-time single** and **batch CSV** predictions
        - Provide **threshold tuning** for precision-recall trade-off control
        """)

        st.subheader("🔄 Pipeline Architecture")
        st.markdown("""
        ```
        Raw CSV (100K rows)
            │
            ▼
        [A] EXTRACT   — Schema validation, null/duplicate checks, EDA
            │
            ▼
        [B] TRANSFORM — Date engineering, Label Encoding, StandardScaler,
                        custom SMOTE (98K synthetic samples), 80/20 split
            │
            ▼
        [C] LOAD      — SQLite (transactions + model_performance),
                        joblib artefacts, JSON metadata
            │
            ▼
        TRAIN         — 5-fold CV + final fit × 4 models
            │
            ▼
        EVALUATE      — 8 metrics, PR curves, threshold analysis, SHAP
            │
            ▼
        DASHBOARD     — 8-page Streamlit app (this screen)
        ```
        """)

    with col_right:
        st.subheader("📊 Dataset at a Glance")
        st.markdown("""
        | Attribute         | Value           |
        |:-----------------|:----------------|
        | Total Records    | 100,000         |
        | Raw Features     | 7               |
        | Engineered Feats | 7 (after ETL)   |
        | Fraud Rate       | 1.0%            |
        | After SMOTE      | 198,000 rows    |
        | Train / Test     | 80% / 20%       |
        | Date Range       | Jan–Dec 2023    |
        """)

        st.subheader("📐 Evaluation Metrics Used")
        metrics_html = """
        <span class="chip chip-blue">Accuracy</span>
        <span class="chip chip-green">Precision</span>
        <span class="chip chip-red">Recall ⭐</span>
        <span class="chip chip-purple">F1 Score</span>
        <span class="chip chip-blue">ROC-AUC</span>
        <span class="chip chip-green">PR-AUC</span>
        <span class="chip chip-red">MCC</span>
        <span class="chip chip-purple">Brier Score</span>
        """
        st.markdown(metrics_html, unsafe_allow_html=True)
        st.caption("⭐ Recall is the primary metric — a missed fraud is more costly than a false alarm.")

    st.markdown("---")
    st.subheader("🤖 Models Trained")
    m1, m2, m3, m4 = st.columns(4)
    m1.success("**Logistic Regression**\nBaseline linear model\nclass_weight=balanced")
    m2.success("**Random Forest**\n200 trees, depth 12\nclass_weight=balanced")
    m3.success("**XGBoost / GBM**\n200 estimators\nlr=0.05, depth=5")
    m4.success("**K-Nearest Neighbours**\nk=7, distance weights\nEuclidean metric")

    img = MODEL_DIR / "class_imbalance.png"
    if img.exists():
        st.markdown("---")
        st.subheader("⚖️ Class Imbalance — Before & After SMOTE")
        st.image(str(img), use_column_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — ETL Process
# ─────────────────────────────────────────────────────────────────────────────

elif page == PAGES[1]:
    st.title("⚙️ ETL Pipeline")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["📥 Extract", "🔧 Transform", "💾 Load"])
    df_clean, _ = load_db_data()

    with tab1:
        st.subheader("A. Extract — Raw Data Ingestion")
        st.markdown("""
        **Steps performed:**
        - ✅ CSV loaded with `pandas.read_csv()` — 100,000 rows × 7 columns
        - ✅ Schema validated (all 7 required columns present)
        - ✅ Null check — **0 null values** found
        - ✅ Duplicate check — **0 duplicate rows** found
        - ✅ Class imbalance documented: **99% legit | 1% fraud**
        - ✅ Dataset statistics exported to `models/data_stats.json`
        """)

        raw_df = pd.read_csv(ROOT / "data" / "credit_card_fraud_dataset.csv").head(10)
        st.subheader("Raw Data Preview (first 10 rows)")
        st.dataframe(raw_df, use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rows",   "100,000")
        c2.metric("Fraud Cases",  "1,000 (1%)")
        c3.metric("Null Values",  "0")
        c4.metric("Duplicates",   "0")

    with tab2:
        st.subheader("B. Transform — Feature Engineering & Preprocessing")
        st.markdown("""
        | Step | Action | Detail |
        |------|--------|--------|
        | 1 | Drop surrogate key | `TransactionID` removed |
        | 2 | Date parsing | `TransactionDate` → `DayOfWeek`, `DayOfMonth`, `Month` |
        | 3 | Null/duplicate removal | 0 rows removed |
        | 4 | Label Encoding | `TransactionType` (2 classes), `Location` (10 cities) |
        | 5 | Standard Scaling | μ=0, σ=1 across all numerical features |
        | 6 | Custom SMOTE | 98,000 synthetic minority samples (k=5 NN interpolation) |
        | 7 | Stratified Split | 80% train / 20% test — preserves class ratio |
        """)

        st.subheader("Cleaned Data Preview")
        st.dataframe(df_clean.head(10), use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Before SMOTE", "100,000 rows")
        c2.metric("After SMOTE",  "198,000 rows")
        c3.metric("Balance",      "50% / 50%")

        img = MODEL_DIR / "class_imbalance.png"
        if img.exists():
            st.image(str(img), use_column_width=True)

    with tab3:
        st.subheader("C. Load — Artefact Persistence")
        st.markdown("""
        **Artefacts saved after ETL + Training:**

        | Artefact | Path | Description |
        |----------|------|-------------|
        | `transactions` | `database/fraud_detection.db` | 100K cleaned rows |
        | `model_performance` | `database/fraud_detection.db` | Metrics per model |
        | `scaler.pkl` | `models/` | StandardScaler for inference |
        | `splits.pkl` | `models/` | Train/test arrays |
        | `y_raw.npy` | `models/` | Pre-SMOTE labels |
        | `y_smote.npy` | `models/` | Post-SMOTE labels |
        | `feature_names.json` | `models/` | Feature order |
        | `label_encoders.json` | `models/` | Category mappings |
        | `data_stats.json` | `models/` | EDA statistics |
        | `cv_results.json` | `models/` | 5-fold CV scores |
        | `model_metadata.json` | `models/` | Training times & sizes |
        | `eval_results.json` | `models/` | Full evaluation data |
        | `threshold_recommendations.json` | `models/` | Optimal thresholds |
        | `*.pkl` (4 models) | `models/` | Serialised model objects |
        """)
        st.info(f"📦 Database: `{DB_PATH}`")
        st.success("All artefacts successfully persisted ✓")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — Model Performance
# ─────────────────────────────────────────────────────────────────────────────

elif page == PAGES[2]:
    st.title("📊 Model Performance")
    st.markdown("---")

    results = load_eval()
    if not results:
        st.error("eval_results.json not found. Please run evaluate.py first.")
        st.stop()

    # ── Cross-Validation scores ───────────────────────────────────────────────
    cv  = load_cv_results()
    meta = load_model_metadata()

    if cv:
        st.subheader("🔁 5-Fold Stratified Cross-Validation")
        st.caption("Mean ± Std across 5 folds on the SMOTE training set.")
        cv_rows = []
        for name, scores in cv.items():
            cv_rows.append({
                "Model":      name,
                "CV Acc":     f"{scores['accuracy']['mean']:.4f} ± {scores['accuracy']['std']:.4f}",
                "CV Prec":    f"{scores['precision']['mean']:.4f} ± {scores['precision']['std']:.4f}",
                "CV Recall":  f"{scores['recall']['mean']:.4f} ± {scores['recall']['std']:.4f}",
                "CV F1":      f"{scores['f1']['mean']:.4f} ± {scores['f1']['std']:.4f}",
                "CV AUC":     f"{scores['roc_auc']['mean']:.4f} ± {scores['roc_auc']['std']:.4f}",
            })
        st.dataframe(pd.DataFrame(cv_rows), use_container_width=True, hide_index=True)
        st.markdown("---")

    # ── Test-set metrics table ────────────────────────────────────────────────
    st.subheader("📋 Test-Set Performance")
    st.caption("⭐ Recall is critical — missing a fraud case has higher cost than a false alarm.")

    rows = []
    for r in results:
        rows.append({
            "Model":         r["name"],
            "Accuracy":      f"{r['accuracy']:.4f}",
            "Precision":     f"{r['precision']:.4f}",
            "Recall ⭐":      f"{r['recall']:.4f}",
            "F1 Score":      f"{r['f1_score']:.4f}",
            "ROC-AUC":       f"{r['roc_auc']:.4f}",
            "PR-AUC":        f"{r.get('pr_auc', 'N/A')}",
            "MCC":           f"{r.get('mcc', 'N/A')}",
            "Brier ↓":       f"{r.get('brier_score', 'N/A')}",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    best_auc = max(results, key=lambda x: x["roc_auc"])
    best_f1  = max(results, key=lambda x: x["f1_score"])
    best_pr  = max(results, key=lambda x: x.get("pr_auc", 0))
    c1, c2, c3 = st.columns(3)
    c1.success(f"🏆 Best ROC-AUC: **{best_auc['name']}** ({best_auc['roc_auc']:.4f})")
    c2.success(f"🏆 Best F1:      **{best_f1['name']}** ({best_f1['f1_score']:.4f})")
    c3.success(f"🏆 Best PR-AUC:  **{best_pr['name']}** ({best_pr.get('pr_auc', 'N/A')})")

    # ── Training metadata ─────────────────────────────────────────────────────
    if meta:
        st.markdown("---")
        st.subheader("⏱️ Training Time & Model Size")
        meta_rows = []
        for name, m in meta.items():
            meta_rows.append({
                "Model":          name,
                "Training Time":  f"{m.get('training_time_s', 'N/A')} s",
                "Model Size":     f"{m.get('model_size_kb', 'N/A')} KB",
                "CV F1 (mean)":   m.get("cv_f1_mean", "N/A"),
                "CV AUC (mean)":  m.get("cv_auc_mean", "N/A"),
            })
        st.dataframe(pd.DataFrame(meta_rows), use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Charts ────────────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📈 ROC Curves")
        img = MODEL_DIR / "roc_curves.png"
        if img.exists():
            st.image(str(img), use_column_width=True)

    with col2:
        st.subheader("📈 Precision-Recall Curves")
        img = MODEL_DIR / "pr_curves.png"
        if img.exists():
            st.image(str(img), use_column_width=True)
        else:
            st.info("Re-run evaluate.py to generate PR curves.")

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("📊 F1 Score Comparison")
        img = MODEL_DIR / "f1_comparison.png"
        if img.exists():
            st.image(str(img), use_column_width=True)

    with col4:
        st.subheader("🕸️ Radar Chart")
        img = MODEL_DIR / "radar_chart.png"
        if img.exists():
            st.image(str(img), use_column_width=True)
        else:
            st.info("Re-run evaluate.py to generate radar chart.")

    st.markdown("---")
    st.subheader("🧮 Confusion Matrices")
    img = MODEL_DIR / "confusion_matrices.png"
    if img.exists():
        st.image(str(img), use_column_width=True)

    # ── Metric explainer ──────────────────────────────────────────────────────
    st.markdown("---")
    with st.expander("📖 Metric Definitions"):
        st.markdown("""
        | Metric | Formula | Why it matters |
        |--------|---------|---------------|
        | **Accuracy** | (TP+TN)/(TP+TN+FP+FN) | Overall correctness — misleading on imbalanced data |
        | **Precision** | TP/(TP+FP) | Of all flagged transactions, how many are truly fraud? |
        | **Recall ⭐** | TP/(TP+FN) | Of all actual frauds, how many did we catch? |
        | **F1 Score** | 2·P·R/(P+R) | Harmonic mean — balances precision & recall |
        | **ROC-AUC** | Area under ROC | Ranking ability across all thresholds |
        | **PR-AUC** | Area under PR curve | Better than ROC-AUC for imbalanced datasets |
        | **MCC** | Balanced metric in [-1,+1] | Best single metric for imbalanced classification |
        | **Brier Score ↓** | Mean squared prob error | Calibration quality — lower is better |
        """)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — Feature Importance
# ─────────────────────────────────────────────────────────────────────────────

elif page == PAGES[3]:
    st.title("🌲 Feature Importance")
    st.markdown("---")
    st.markdown("""
    Feature importances reveal which transaction attributes most strongly predict fraud.
    **Random Forest** and **XGBoost** provide native Gini-based importance scores.
    Higher score = stronger predictor.
    """)

    img = MODEL_DIR / "feature_importance.png"
    if img.exists():
        st.image(str(img), use_column_width=True)

    st.markdown("---")
    st.subheader("🔑 Feature Descriptions & Fraud Relevance")
    feat_data = {
        "Feature":       ["Amount", "MerchantID", "Location", "TransactionType",
                          "DayOfWeek", "DayOfMonth", "Month"],
        "Type":          ["Numerical", "Categorical", "Categorical", "Categorical",
                          "Temporal", "Temporal", "Temporal"],
        "Encoding":      ["Raw float", "Raw integer", "LabelEncoder (0–9)",
                          "LabelEncoder (0–1)", "0=Mon … 6=Sun", "1–31", "1–12"],
        "Fraud Signal":  [
            "High amounts may signal card testing or large purchases",
            "Certain merchants attract disproportionate fraud",
            "Unusual city may indicate stolen card used remotely",
            "Refund transactions can be abused for fund extraction",
            "Fraud clusters on weekends / late-week",
            "Suspicious spikes at month start/end (billing cycles)",
            "Seasonal fraud peaks (holidays, tax season)",
        ],
    }
    st.dataframe(pd.DataFrame(feat_data), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5 — Threshold Tuning  (NEW)
# ─────────────────────────────────────────────────────────────────────────────

elif page == PAGES[4]:
    st.title("🎯 Decision Threshold Tuning")
    st.markdown("""
    Adjusting the **decision threshold** lets you control the trade-off between
    **Precision** (fewer false alarms) and **Recall** (fewer missed frauds).
    The default threshold is **0.50** but the optimal threshold (max F1) is often lower.
    """)
    st.markdown("---")

    results = load_eval()
    if not results:
        st.error("Run evaluate.py first to generate curve data.")
        st.stop()

    col_sel, col_thresh = st.columns([1, 2])

    with col_sel:
        model_name = st.selectbox(
            "Select model", [r["name"] for r in results], index=0
        )

    r = next(x for x in results if x["name"] == model_name)

    opt_thresh = r.get("optimal_threshold", 0.5)
    with col_thresh:
        threshold = st.slider(
            "Decision Threshold",
            min_value=0.01, max_value=0.99,
            value=float(opt_thresh),
            step=0.01,
            help="Fraud is predicted when probability ≥ threshold",
        )

    # Interpolate metrics at the chosen threshold
    thresh_arr = np.array(r.get("thresh_range", [0.5]))
    idx = int(np.argmin(np.abs(thresh_arr - threshold)))
    f1_t   = r.get("thresh_f1",   [r["f1_score"]])[idx]
    prec_t = r.get("thresh_prec", [r["precision"]])[idx]
    rec_t  = r.get("thresh_rec",  [r["recall"]])[idx]

    st.markdown("---")

    # KPIs at selected threshold
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Threshold", f"{threshold:.2f}", "blue")
    with c2:
        kpi("Precision @ threshold", f"{prec_t:.4f}", "green")
    with c3:
        kpi("Recall @ threshold",    f"{rec_t:.4f}", "red")
    with c4:
        kpi("F1 @ threshold",        f"{f1_t:.4f}", "purple")

    # Comparison: default vs optimal vs custom
    st.markdown("---")
    st.subheader("📊 Threshold Comparison")
    comp = pd.DataFrame([
        {
            "Threshold":  "Default (0.50)",
            "Precision":  r["precision"],
            "Recall":     r["recall"],
            "F1 Score":   r["f1_score"],
        },
        {
            "Threshold":  f"Optimal ({opt_thresh:.2f}) — max F1",
            "Precision":  r.get("prec_at_optimal", "N/A"),
            "Recall":     r.get("rec_at_optimal",  "N/A"),
            "F1 Score":   r.get("f1_at_optimal",   "N/A"),
        },
        {
            "Threshold":  f"Custom ({threshold:.2f}) — slider",
            "Precision":  round(prec_t, 4),
            "Recall":     round(rec_t,  4),
            "F1 Score":   round(f1_t,   4),
        },
    ])
    st.dataframe(comp, use_container_width=True, hide_index=True)

    # Threshold analysis chart
    st.markdown("---")
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.subheader("🔬 F1 / Precision / Recall vs Threshold")
        if "thresh_range" in r:
            fig, ax = _dark_fig(6, 4)
            ax.plot(r["thresh_range"], r["thresh_f1"],   color="#55A868", lw=2,   label="F1")
            ax.plot(r["thresh_range"], r["thresh_prec"], color="#4C72B0", lw=1.8, label="Precision")
            ax.plot(r["thresh_range"], r["thresh_rec"],  color="#C44E52", lw=1.8, label="Recall")
            ax.axvline(threshold,   color="#F0A500", lw=2, linestyle="--", alpha=0.9,
                       label=f"Current={threshold:.2f}")
            ax.axvline(opt_thresh, color="#8172B2", lw=1.5, linestyle=":",
                       label=f"Optimal={opt_thresh:.2f}")
            ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
            _style(ax, f"{model_name} — Threshold Analysis", "Threshold", "Score")
            ax.legend(fontsize=8, facecolor=_BG, edgecolor="#444", labelcolor=_W)
            st.image(_fig_to_img(fig), use_column_width=True)
        else:
            img = MODEL_DIR / "threshold_analysis.png"
            if img.exists():
                st.image(str(img), use_column_width=True)

    with col_chart2:
        st.subheader("📈 Precision-Recall Curve")
        if "pr_precision" in r:
            fig, ax = _dark_fig(6, 4)
            ax.plot(r["pr_recall"], r["pr_precision"],
                    color=PALETTE.get(model_name, "#4C72B0"), lw=2,
                    label=f"PR-AUC={r.get('pr_auc', 'N/A'):.3f}")
            ax.axhline(0.5, color="white", lw=1, linestyle="--", alpha=0.4,
                       label="Baseline")
            ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
            _style(ax, "Precision-Recall Curve", "Recall", "Precision")
            ax.legend(fontsize=9, facecolor=_BG, edgecolor="#444", labelcolor=_W)
            st.image(_fig_to_img(fig), use_column_width=True)

    st.markdown("---")
    with st.expander("💡 How to choose the right threshold"):
        st.markdown("""
        **Use a lower threshold when** → You want to catch more fraud even at the cost of
        more false positives.  Banks typically prefer this (missing fraud is expensive).

        **Use a higher threshold when** → You want fewer false alarms.  Good when fraud
        team capacity is limited and over-alerting leads to alert fatigue.

        **Recommended:** Start at the **Optimal threshold** (max F1), then adjust
        based on the business cost ratio of FN vs FP.
        """)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 6 — Batch Prediction  (NEW)
# ─────────────────────────────────────────────────────────────────────────────

elif page == PAGES[5]:
    st.title("📦 Batch Prediction")
    st.markdown("""
    Upload a CSV of transactions to get **real-time fraud predictions** for an entire
    dataset at once.  Results can be downloaded as an annotated CSV.
    """)
    st.markdown("---")

    models  = load_all_models()
    scaler  = load_scaler()
    le_maps = load_label_encoders()

    # ── Expected format explainer ─────────────────────────────────────────────
    with st.expander("📋 Expected CSV Format"):
        st.markdown("""
        Upload a CSV matching the raw dataset format.  The following columns are required:

        | Column | Type | Example |
        |--------|------|---------|
        | `TransactionDate` | String (DD-MM-YYYY) | `15-06-2023` |
        | `Amount` | Float | `2547.30` |
        | `MerchantID` | Integer | `342` |
        | `TransactionType` | String | `purchase` or `refund` |
        | `Location` | String | `Mumbai` |
        | `IsFraud` | Integer (optional) | `0` or `1` |

        `TransactionID` is ignored if present.  `IsFraud` is used for accuracy reporting
        if available but is not required for prediction.
        """)

        # Sample CSV download
        sample = pd.DataFrame({
            "TransactionDate":  ["15-06-2023", "20-07-2023", "01-08-2023"],
            "Amount":           [2500.0, 150.0, 9800.0],
            "MerchantID":       [342, 100, 999],
            "TransactionType":  ["purchase", "purchase", "refund"],
            "Location":         ["Mumbai", "Delhi", "Chennai"],
            "IsFraud":          [0, 0, 1],
        })
        st.download_button(
            "⬇️ Download Sample CSV",
            data=sample.to_csv(index=False),
            file_name="sample_transactions.csv",
            mime="text/csv",
        )

    # ── Settings ──────────────────────────────────────────────────────────────
    col_model, col_thresh, col_risk = st.columns(3)
    with col_model:
        batch_model = st.selectbox("Model", list(models.keys()), index=1)
    with col_thresh:
        thres_recs = load_threshold_recommendations()
        default_t  = thres_recs.get(batch_model, {}).get("optimal_threshold", 0.5)
        batch_threshold = st.slider(
            "Decision Threshold", 0.01, 0.99, float(default_t), 0.01,
            help="Adjust to balance Precision vs Recall",
        )
    with col_risk:
        st.metric("Recommended Threshold", f"{default_t:.2f}", "Optimal (max F1)")

    st.markdown("---")

    # ── File upload ───────────────────────────────────────────────────────────
    uploaded = st.file_uploader("Upload transactions CSV", type=["csv"])

    def _preprocess_batch(df_upload: pd.DataFrame) -> np.ndarray:
        """Apply the same preprocessing as ETL.transform() to an uploaded CSV."""
        df = df_upload.copy()
        if "TransactionID" in df.columns:
            df.drop(columns=["TransactionID"], inplace=True)

        df["TransactionDate"] = pd.to_datetime(
            df["TransactionDate"], format="%d-%m-%Y", errors="coerce"
        )
        df["DayOfWeek"]  = df["TransactionDate"].dt.dayofweek.fillna(2).astype(int)
        df["DayOfMonth"] = df["TransactionDate"].dt.day.fillna(15).astype(int)
        df["Month"]      = df["TransactionDate"].dt.month.fillna(6).astype(int)
        df.drop(columns=["TransactionDate"], errors="ignore", inplace=True)

        # Encode with saved mappings
        txtype_map = le_maps.get("TransactionType", {})
        loc_map    = le_maps.get("Location", {})
        df["TransactionType"] = (
            df["TransactionType"].astype(str).map(txtype_map).fillna(0).astype(int)
        )
        df["Location"] = (
            df["Location"].astype(str).map(loc_map).fillna(0).astype(int)
        )

        # Keep only the model feature columns in correct order
        feature_names = load_feature_names()
        for col in feature_names:
            if col not in df.columns:
                df[col] = 0
        X = df[feature_names].values.astype(float)
        return scaler.transform(X)

    if uploaded is not None:
        try:
            df_upload = pd.read_csv(uploaded)
            st.subheader(f"Preview — {len(df_upload):,} transactions uploaded")
            st.dataframe(df_upload.head(5), use_container_width=True)

            with st.spinner("Running predictions …"):
                X_batch = _preprocess_batch(df_upload)
                model   = models[batch_model]
                probs   = model.predict_proba(X_batch)[:, 1]
                preds   = (probs >= batch_threshold).astype(int)
                scores  = np.array([
                    compute_relative_risk_score(p) for p in probs
                ])

            # Build results DataFrame
            df_result = df_upload.copy()
            df_result["Fraud_Probability"] = np.round(probs, 4)
            df_result["Risk_Score_0_100"]  = np.round(scores, 1)
            df_result["Predicted_Fraud"]   = preds
            df_result["Risk_Level"]        = [
                "🔴 High" if s > 60 else ("🟡 Medium" if s > 40 else "🟢 Low")
                for s in scores
            ]

            st.markdown("---")

            # Summary KPIs
            n_fraud   = int(preds.sum())
            n_legit   = len(preds) - n_fraud
            fraud_pct = n_fraud / len(preds) * 100
            avg_score = float(scores[preds == 1].mean()) if n_fraud > 0 else 0

            c1, c2, c3, c4 = st.columns(4)
            with c1: kpi("Total Transactions", f"{len(preds):,}", "blue")
            with c2: kpi("Flagged as Fraud",   f"{n_fraud:,}",    "red",
                         f"{fraud_pct:.2f}% of total")
            with c3: kpi("Legitimate",         f"{n_legit:,}",   "green")
            with c4: kpi("Avg Risk Score (fraud)", f"{avg_score:.1f}", "yellow")

            # If ground truth available
            if "IsFraud" in df_upload.columns:
                y_true = df_upload["IsFraud"].values
                try:
                    rec   = recall_score(y_true, preds, zero_division=0)
                    prec  = precision_score(y_true, preds, zero_division=0)
                    f1    = f1_score(y_true, preds, zero_division=0)
                    auc   = roc_auc_score(y_true, probs)
                    st.success(
                        f"**Ground Truth Available** — "
                        f"Recall={rec:.4f}  Precision={prec:.4f}  "
                        f"F1={f1:.4f}  ROC-AUC={auc:.4f}"
                    )
                except Exception:
                    pass

            st.markdown("---")

            # Risk distribution chart
            col_ch1, col_ch2 = st.columns(2)
            with col_ch1:
                fig, ax = _dark_fig(5, 3.5)
                ax.hist(probs, bins=40, color="#4C72B0", edgecolor="#333", alpha=0.85)
                ax.axvline(batch_threshold, color="#F0A500", lw=2, linestyle="--",
                           label=f"Threshold={batch_threshold:.2f}")
                _style(ax, "Fraud Probability Distribution",
                       "P(Fraud)", "Count")
                ax.legend(fontsize=8, facecolor=_BG, edgecolor="#444", labelcolor=_W)
                st.image(_fig_to_img(fig), use_column_width=True)

            with col_ch2:
                risk_counts = {
                    "High (>60)":   int((scores > 60).sum()),
                    "Medium (40-60)": int(((scores >= 40) & (scores <= 60)).sum()),
                    "Low (<40)":    int((scores < 40).sum()),
                }
                fig2, ax2 = _dark_fig(5, 3.5)
                bars = ax2.bar(
                    risk_counts.keys(),
                    risk_counts.values(),
                    color=["#C44E52", "#F0A500", "#55A868"],
                    edgecolor="#333",
                )
                for bar, val in zip(bars, risk_counts.values()):
                    ax2.text(bar.get_x() + bar.get_width()/2,
                             bar.get_height() + 0.5,
                             str(val), ha="center", color=_W, fontsize=10)
                _style(ax2, "Risk Level Distribution", "Risk Level", "Count")
                st.image(_fig_to_img(fig2), use_column_width=True)

            # Full results table (top 50 flagged)
            st.markdown("---")
            st.subheader("🚨 Top Flagged Transactions")
            flagged = (
                df_result[df_result["Predicted_Fraud"] == 1]
                .sort_values("Fraud_Probability", ascending=False)
                .head(50)
            )
            st.dataframe(flagged, use_container_width=True, hide_index=True)

            # Download
            st.download_button(
                "⬇️ Download Full Results CSV",
                data=df_result.to_csv(index=False),
                file_name=f"fraud_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )

        except Exception as e:
            st.error(f"Error processing file: {e}")
            st.exception(e)
    else:
        st.info("👆 Upload a CSV file to run batch fraud predictions.")
        st.markdown("""
        **Batch prediction workflow:**
        1. Format your CSV to match the raw dataset schema (see expander above)
        2. Choose a model and decision threshold
        3. Upload the file — predictions appear instantly
        4. Download the annotated results CSV with fraud probabilities and risk scores
        """)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 7 — Live Prediction  (enhanced)
# ─────────────────────────────────────────────────────────────────────────────

elif page == PAGES[6]:
    st.title("🔍 Live Fraud Prediction")
    st.markdown("Enter transaction details to get an instant fraud risk assessment.")
    st.markdown("---")

    models        = load_all_models()
    scaler        = load_scaler()
    feature_names = load_feature_names()
    le_maps       = load_label_encoders()
    thres_recs    = load_threshold_recommendations()

    TXTYPE_MAP   = le_maps.get("TransactionType", {})
    LOCATION_MAP = le_maps.get("Location", {})

    col_form, col_result = st.columns([1, 1])

    with col_form:
        st.subheader("📝 Transaction Details")
        model_choice = st.selectbox("Select Model", list(models.keys()))
        opt_t        = thres_recs.get(model_choice, {}).get("optimal_threshold", 0.5)
        threshold    = st.slider(
            "Decision Threshold",
            0.01, 0.99, float(opt_t), 0.01,
            help=f"Optimal for {model_choice}: {opt_t:.2f}",
        )
        st.caption(f"Recommended (max F1) threshold for {model_choice}: **{opt_t:.2f}**")

        st.markdown("---")
        amount       = st.number_input("💰 Transaction Amount ($)", 1.0, 10_000.0, 2500.0, 50.0)
        merchant_id  = st.number_input("🏪 Merchant ID", 1, 1000, 500)
        tx_type      = st.selectbox("🔄 Transaction Type",  list(TXTYPE_MAP.keys()))
        location     = st.selectbox("📍 Location",          list(LOCATION_MAP.keys()))
        day_of_week  = st.slider("📅 Day of Week (0=Mon, 6=Sun)", 0, 6, 2)
        day_of_month = st.slider("📅 Day of Month", 1, 31, 15)
        month        = st.slider("📅 Month", 1, 12, 6)

        predict_btn = st.button("🔍 Predict Fraud", type="primary", use_container_width=True)

    with col_result:
        st.subheader("🎯 Prediction Result")

        if predict_btn:
            raw_input = np.array([[
                amount, merchant_id,
                TXTYPE_MAP.get(tx_type, 0),
                LOCATION_MAP.get(location, 0),
                day_of_week, day_of_month, month,
            ]], dtype=float)
            scaled_input = scaler.transform(raw_input)

            model = models[model_choice]
            prob  = float(model.predict_proba(scaled_input)[0][1])
            pred  = int(prob >= threshold)
            score = compute_relative_risk_score(prob)
            rl    = risk_level(prob)

            if pred == 1 or score > 55:
                st.error("🚨 **SUSPICIOUS TRANSACTION — Elevated Fraud Risk**")
            else:
                st.success("✅ **LOW RISK — Likely Legitimate**")

            c1, c2 = st.columns(2)
            c1.metric("Raw Probability",    f"{prob*100:.2f}%")
            c2.metric("Relative Risk Score", f"{score:.1f} / 100")
            st.progress(score / 100)

            risk_badge = {"Low":"🟢 Low", "Medium":"🟡 Medium", "High":"🔴 High"}
            st.markdown(f"**Risk Level:** {risk_badge.get(rl, rl)}")
            st.markdown(f"**Predicted:** {'🚨 Fraud' if pred else '✅ Legitimate'}  "
                        f"(at threshold {threshold:.2f})")

            # ── Feature contribution breakdown ────────────────────────────────
            st.markdown("---")
            st.subheader("🔬 Feature Contribution Breakdown")

            feat_vals = raw_input[0]
            feat_labels = [
                f"Amount={feat_vals[0]:.0f}",
                f"MerchantID={feat_vals[1]:.0f}",
                f"TxType={tx_type}",
                f"Location={location}",
                f"DayOfWeek={int(feat_vals[4])}",
                f"DayOfMonth={int(feat_vals[5])}",
                f"Month={int(feat_vals[6])}",
            ]
            feat_scaled = scaled_input[0]

            # Colour bars by direction: positive scaled values push toward fraud
            colors = ["#C44E52" if v > 0 else "#4C72B0" for v in feat_scaled]
            fig, ax = _dark_fig(6, 3.5)
            ax.barh(feat_labels, feat_scaled, color=colors, edgecolor="#333")
            ax.axvline(0, color="white", lw=0.8, linestyle="--")
            _style(ax, "Scaled Feature Values (red=above avg, blue=below avg)",
                   "Scaled Value (σ units)")
            st.image(_fig_to_img(fig), use_column_width=True)
            st.caption(
                "Values in σ units relative to training mean.  "
                "Red bars (above average) may contribute to a higher risk score."
            )

            # ── All models comparison ─────────────────────────────────────────
            st.markdown("---")
            st.subheader("📊 All Models Comparison")
            comp_rows = []
            for mname, mobj in models.items():
                p   = float(mobj.predict_proba(scaled_input)[0][1])
                s   = compute_relative_risk_score(p)
                opt = thres_recs.get(mname, {}).get("optimal_threshold", 0.5)
                pd_ = int(p >= opt)
                comp_rows.append({
                    "Model":        mname,
                    "Probability":  f"{p*100:.2f}%",
                    "Risk Score":   f"{s:.1f}",
                    "Verdict":      "🚨 Fraud" if pd_ else "✅ Legit",
                    "Risk Level":   risk_level(p),
                    "Threshold Used": f"{opt:.2f}",
                })
            st.dataframe(pd.DataFrame(comp_rows), hide_index=True,
                         use_container_width=True)
        else:
            st.info("👈 Fill in the transaction details and click **Predict Fraud**.")
            st.markdown("""
            **How prediction works:**
            1. Input is label-encoded and scaled identically to training
            2. Model returns a raw fraud probability
            3. A **Relative Risk Score (0–100)** normalises this for display
            4. The decision threshold determines the final Fraud / Legitimate verdict

            **Tip:** Try `Amount=9000`, `TransactionType=refund`,
            `MerchantID=999` for an elevated risk score.
            """)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 8 — Transaction Analytics  (NEW)
# ─────────────────────────────────────────────────────────────────────────────

elif page == PAGES[7]:
    st.title("📈 Transaction Analytics")
    st.markdown("Exploratory analysis of fraud patterns across time, location, and transaction type.")
    st.markdown("---")

    # ── Try data_stats.json first; fall back to live SQLite query ─────────────
    stats = load_data_stats()

    if stats:
        # ── Summary KPIs ──────────────────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        with c1: kpi("Total Transactions", f"{stats['total_records']:,}",  "blue")
        with c2: kpi("Fraud Cases",        f"{stats['fraud_records']:,}",  "red",
                     f"{stats['fraud_rate']*100:.2f}% rate")
        with c3: kpi("Unique Merchants",   f"{stats['unique_merchants']:,}", "green")
        with c4: kpi("Unique Locations",   f"{stats['unique_locations']:,}", "purple")

        st.markdown("---")
        tab_time, tab_amount, tab_loc, tab_merch = st.tabs(
            ["📅 Time Patterns", "💰 Amount Analysis", "📍 Location & Type", "🏪 Merchant Risk"]
        )

        # ── Time Patterns ─────────────────────────────────────────────────────
        with tab_time:
            col1, col2 = st.columns(2)
            dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

            with col1:
                st.subheader("Fraud Rate by Day of Week")
                fig, ax = _dark_fig(5, 3.5)
                vals = stats.get("dow_fraud_rate", [0]*7)
                colors = ["#C44E52" if v == max(vals) else "#4C72B0" for v in vals]
                ax.bar(dow_names, [v*100 for v in vals], color=colors, edgecolor="#333")
                _style(ax, "", "Day of Week", "Fraud Rate (%)")
                st.image(_fig_to_img(fig), use_column_width=True)

            with col2:
                st.subheader("Fraud Rate by Month")
                fig, ax = _dark_fig(5, 3.5)
                months = list(range(1, 13))
                mnames = ["Jan","Feb","Mar","Apr","May","Jun",
                          "Jul","Aug","Sep","Oct","Nov","Dec"]
                vals   = stats.get("month_fraud_rate", [0]*12)
                ax.plot(mnames, [v*100 for v in vals],
                        color="#C44E52", marker="o", lw=2)
                ax.fill_between(mnames, [v*100 for v in vals],
                                alpha=0.2, color="#C44E52")
                _style(ax, "", "Month", "Fraud Rate (%)")
                ax.tick_params(axis="x", rotation=45)
                st.image(_fig_to_img(fig), use_column_width=True)

        # ── Amount Analysis ───────────────────────────────────────────────────
        with tab_amount:
            a_stats = stats.get("amount_stats", {})
            c1, c2, c3 = st.columns(3)
            c1.metric("Overall Mean Amount", f"${a_stats.get('overall',{}).get('mean',0):,.2f}")
            c2.metric("Fraud Mean Amount",   f"${a_stats.get('fraud', {}).get('mean',0):,.2f}")
            c3.metric("Legit Mean Amount",   f"${a_stats.get('legit', {}).get('mean',0):,.2f}")

            if "hist_edges" in a_stats:
                fig, ax = _dark_fig(8, 4)
                edges = a_stats["hist_edges"]
                centers = [(edges[i]+edges[i+1])/2 for i in range(len(edges)-1)]
                w = (edges[1] - edges[0]) * 0.45
                ax.bar([c - w/2 for c in centers], a_stats["hist_legit"],
                       width=w, color="#4C72B0", alpha=0.8, label="Legitimate", edgecolor="#222")
                ax.bar([c + w/2 for c in centers], a_stats["hist_fraud"],
                       width=w, color="#C44E52", alpha=0.9, label="Fraud",      edgecolor="#222")
                _style(ax, "Transaction Amount Distribution", "Amount ($)", "Count")
                ax.legend(fontsize=9, facecolor=_BG, edgecolor="#444", labelcolor=_W)
                st.image(_fig_to_img(fig), use_column_width=True)
                st.caption(
                    "Both fraud and legitimate distributions are similar — "
                    "amount alone is not a strong fraud predictor. "
                    "Models rely on *combinations* of features."
                )

        # ── Location & Transaction Type ───────────────────────────────────────
        with tab_loc:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Fraud Rate by Location")
                loc_data = stats.get("location_fraud", {})
                if loc_data:
                    ldf = pd.DataFrame([
                        {"Location": k, "Fraud Rate (%)": round(v["fraud_rate"]*100, 2),
                         "Transactions": v["count"]}
                        for k, v in loc_data.items()
                    ]).sort_values("Fraud Rate (%)", ascending=False)

                    fig, ax = _dark_fig(5, 4)
                    colors  = [
                        "#C44E52" if v > ldf["Fraud Rate (%)"].mean() else "#4C72B0"
                        for v in ldf["Fraud Rate (%)"]
                    ]
                    ax.barh(ldf["Location"], ldf["Fraud Rate (%)"],
                            color=colors, edgecolor="#333")
                    ax.axvline(ldf["Fraud Rate (%)"].mean(), color="#F0A500",
                               lw=1.5, linestyle="--", label="Average")
                    _style(ax, "", "Fraud Rate (%)")
                    ax.legend(fontsize=8, facecolor=_BG, edgecolor="#444", labelcolor=_W)
                    st.image(_fig_to_img(fig), use_column_width=True)

            with col2:
                st.subheader("Fraud Rate by Transaction Type")
                tx_data = stats.get("txtype_fraud_rate", {})
                if tx_data:
                    fig, ax = _dark_fig(5, 3)
                    names  = list(tx_data.keys())
                    rates  = [v*100 for v in tx_data.values()]
                    colors = ["#C44E52" if v == max(rates) else "#4C72B0" for v in rates]
                    bars   = ax.bar(names, rates, color=colors, edgecolor="#333", width=0.4)
                    for bar, val in zip(bars, rates):
                        ax.text(bar.get_x() + bar.get_width()/2,
                                bar.get_height() + 0.03,
                                f"{val:.2f}%", ha="center", color=_W, fontsize=10)
                    _style(ax, "", "Transaction Type", "Fraud Rate (%)")
                    st.image(_fig_to_img(fig), use_column_width=True)

                st.subheader("Key Insights")
                st.markdown("""
                - Certain locations exhibit above-average fraud rates
                - **Refund transactions** tend to have a higher fraud rate than purchases
                - No single feature alone determines fraud — the model uses combinations
                """)

        # ── Merchant Risk ─────────────────────────────────────────────────────
        with tab_merch:
            st.subheader("🏪 Highest Risk Merchants (min 5 transactions)")
            merch_data = stats.get("high_risk_merchants", {})
            if merch_data:
                mdf = pd.DataFrame([
                    {"MerchantID": k,
                     "Fraud Rate (%)": round(v["fraud_rate"]*100, 2),
                     "Transaction Count": v["count"]}
                    for k, v in merch_data.items()
                ]).sort_values("Fraud Rate (%)", ascending=False)

                fig, ax = _dark_fig(7, 4)
                ax.barh(mdf["MerchantID"].astype(str),
                        mdf["Fraud Rate (%)"],
                        color="#C44E52", edgecolor="#333", alpha=0.85)
                _style(ax, "Top 10 Highest-Risk Merchants", "Fraud Rate (%)", "Merchant ID")
                st.image(_fig_to_img(fig), use_column_width=True)

                st.dataframe(mdf, use_container_width=True, hide_index=True)
            else:
                st.info("Merchant data not available. Re-run ETL to generate.")

    else:
        # Fallback: live compute from SQLite + raw CSV
        st.info(
            "data_stats.json not found.  "
            "Re-run `python src/etl.py` to pre-compute analytics.  "
            "Loading from SQLite …"
        )
        conn = sqlite3.connect(DB_PATH)
        df_live = pd.read_sql("SELECT * FROM transactions", conn)
        conn.close()

        if not df_live.empty:
            c1, c2, c3 = st.columns(3)
            c1.metric("Transactions (SQLite)", f"{len(df_live):,}")
            c2.metric("Fraud Count", f"{int(df_live['IsFraud'].sum()):,}")
            c3.metric("Features", str(df_live.shape[1]))
            st.dataframe(df_live.describe().round(2), use_container_width=True)
        else:
            st.warning("SQLite database is empty. Run the full ETL pipeline first.")