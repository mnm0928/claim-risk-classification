"""
visualise.py
────────────
All plots for the claim risk classification project:

  EDA
    01 — Risk class distribution
    02 — Feature distributions by risk class
    03 — Correlation heatmap

  Model Evaluation
    04 — F1 comparison: baselines vs stacked ensemble
    05 — Confusion matrix (stacked ensemble)
    06 — Per-class ROC curves (one-vs-rest)
    07 — Precision / Recall / F1 per class

  Explainability
    08 — SHAP summary (beeswarm)
    09 — SHAP bar (mean |SHAP|)

  Calibration & Threshold
    10 — Calibration curves (reliability diagram)
    11 — Threshold analysis: precision / recall vs threshold (high-risk class)

Usage:
    python src/visualise.py
"""

import warnings
warnings.filterwarnings("ignore")

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.metrics import (
    confusion_matrix, f1_score, precision_score, recall_score,
    roc_curve, auc, classification_report
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split
import shap

from features import prepare_features

ROOT      = Path(__file__).parent.parent
DATA_PATH = ROOT / "data"  / "claim_risk.csv"
MODEL_DIR = ROOT / "outputs" / "models"
FIG_DIR   = ROOT / "outputs" / "figures"
OUT_DIR   = ROOT / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED    = 42
CLASSES = ["Low", "Medium", "High"]
COLORS  = {"Low": "#1E8449", "Medium": "#E67E22", "High": "#C0392B"}
BLUE    = "#1A5276"
GREY    = "#7F8C8D"
LIGHT   = "#D5E8F5"

plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.labelsize":     11,
    "axes.titlesize":     13,
    "axes.titleweight":   "bold",
    "figure.dpi":         150,
    "savefig.dpi":        180,
    "savefig.bbox":       "tight",
})


# ── Load everything ───────────────────────────────────────────────────────────
def load_all():
    df = pd.read_csv(DATA_PATH)
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    base_models = {}
    for name in ["gbm", "rf", "lr"]:
        with open(MODEL_DIR / f"base_{name}.pkl", "rb") as f:
            base_models[name] = pickle.load(f)
    with open(MODEL_DIR / "meta_learner.pkl", "rb") as f:
        meta_learner = pickle.load(f)

    preds = pd.read_csv(OUT_DIR / "test_predictions.csv")
    return df, X, y, X_train, X_test, y_train, y_test, base_models, meta_learner, preds


def get_test_meta(X_test, base_models):
    parts = [base_models[n].predict_proba(X_test) for n in ["gbm", "rf", "lr"]]
    return np.hstack(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# 01 — Class distribution
# ═══════════════════════════════════════════════════════════════════════════════
def plot_class_dist(df):
    counts = df["risk_label"].value_counts().sort_index()
    labels = [f"{CLASSES[i]}\n({v:,})" for i, v in enumerate(counts.values)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Claim Risk — Class Distribution", fontsize=14, fontweight="bold")

    axes[0].bar(CLASSES, counts.values,
                color=[COLORS[c] for c in CLASSES], edgecolor="white", width=0.6)
    axes[0].set_ylabel("Count")
    axes[0].set_title("Raw counts")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 200, f"{v:,}", ha="center", fontsize=10)

    axes[1].pie(counts.values, labels=labels,
                colors=[COLORS[c] for c in CLASSES],
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[1].set_title("Proportions")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_class_distribution.png")
    plt.close()
    print("  Saved: 01_class_distribution.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 02 — Feature distributions by risk class
# ═══════════════════════════════════════════════════════════════════════════════
def plot_feature_distributions(df):
    features = ["claim_amount", "report_delay_days",
                "inconsistency_flags", "adjuster_response_days"]
    titles   = ["Claim Amount (€)", "Report Delay (days)",
                 "Inconsistency Flags", "Adjuster Response (days)"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Feature Distributions by Risk Class", fontsize=14, fontweight="bold")

    for ax, feat, title in zip(axes.flat, features, titles):
        for label, cls in enumerate(CLASSES):
            subset = df.loc[df["risk_label"] == label, feat]
            cap = subset.quantile(0.97)
            subset = subset.clip(upper=cap)
            ax.hist(subset, bins=40, alpha=0.55,
                    color=COLORS[cls], label=cls, density=True)
        ax.set_title(title)
        ax.set_ylabel("Density")
        ax.legend(frameon=False, fontsize=9)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_feature_distributions.png")
    plt.close()
    print("  Saved: 02_feature_distributions.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 03 — Correlation heatmap
# ═══════════════════════════════════════════════════════════════════════════════
def plot_correlation(df):
    num_cols = ["claim_amount", "prior_claims", "prior_rejected",
                "report_delay_days", "inconsistency_flags",
                "adjuster_response_days", "years_as_customer",
                "premium_annual", "policy_age_months", "risk_label"]
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, linewidths=0.5, ax=ax, vmin=-1, vmax=1,
                annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix", pad=12)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_correlation_heatmap.png")
    plt.close()
    print("  Saved: 03_correlation_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 04 — F1 comparison
# ═══════════════════════════════════════════════════════════════════════════════
def plot_f1_comparison(X_test, y_test, base_models, meta_learner):
    results_path = OUT_DIR / "results_summary.csv"
    df = pd.read_csv(results_path)

    models  = df["model"].tolist()
    f1_vals = df["f1_macro"].tolist()

    colors = [GREY, GREY, GREY, BLUE]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(models, f1_vals, color=colors, edgecolor="white", height=0.5)

    ax.set_xlabel("F1 Score (macro)")
    ax.set_title("Model Comparison — F1 Score (Macro)")
    ax.set_xlim([0, max(f1_vals) * 1.18])

    for bar, val in zip(bars, f1_vals):
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=10)

    # Annotate lift
    best_base = max(f1_vals[:-1])
    ens_val   = f1_vals[-1]
    lift_pct  = (ens_val - best_base) / best_base * 100
    ax.annotate(f"+{lift_pct:.1f}% lift over best baseline",
                xy=(ens_val, 3), xytext=(ens_val * 0.6, 3.4),
                arrowprops={"arrowstyle": "->", "color": BLUE},
                fontsize=10, color=BLUE, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_f1_comparison.png")
    plt.close()
    print("  Saved: 04_f1_comparison.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 05 — Confusion matrix
# ═══════════════════════════════════════════════════════════════════════════════
def plot_confusion_matrix(preds):
    cm = confusion_matrix(preds["y_true"], preds["y_pred"], normalize="true")

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt=".2%", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES,
                linewidths=0.5, ax=ax, annot_kws={"size": 12})
    ax.set_title("Confusion Matrix — Stacked Ensemble (normalised)")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_confusion_matrix.png")
    plt.close()
    print("  Saved: 05_confusion_matrix.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 06 — Per-class ROC curves (OvR)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_roc_curves(preds):
    fig, ax = plt.subplots(figsize=(8, 6))

    for i, cls in enumerate(CLASSES):
        y_bin  = (preds["y_true"] == i).astype(int)
        y_prob = preds[f"prob_{cls.lower()}"]
        fpr, tpr, _ = roc_curve(y_bin, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, color=list(COLORS.values())[i],
                label=f"{cls} risk (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Per-Class ROC Curves (One-vs-Rest)")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_roc_curves.png")
    plt.close()
    print("  Saved: 06_roc_curves.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 07 — Per-class precision / recall / F1
# ═══════════════════════════════════════════════════════════════════════════════
def plot_per_class_metrics(preds):
    metrics = {}
    for i, cls in enumerate(CLASSES):
        y_bin  = (preds["y_true"] == i).astype(int)
        y_pred = (preds["y_pred"] == i).astype(int)
        metrics[cls] = {
            "Precision": precision_score(y_bin, y_pred, zero_division=0),
            "Recall":    recall_score(y_bin, y_pred, zero_division=0),
            "F1":        f1_score(y_bin, y_pred, zero_division=0),
        }

    x = np.arange(len(CLASSES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for j, (metric, color) in enumerate([("Precision", "#1A5276"),
                                           ("Recall",    "#E67E22"),
                                           ("F1",        "#1E8449")]):
        vals = [metrics[c][metric] for c in CLASSES]
        bars = ax.bar(x + j * width, vals, width, label=metric,
                      color=color, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                    f"{v:.2f}", ha="center", fontsize=9)

    ax.set_xticks(x + width)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.12)
    ax.set_title("Per-Class Precision / Recall / F1 — Stacked Ensemble")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_per_class_metrics.png")
    plt.close()
    print("  Saved: 07_per_class_metrics.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 08 & 09 — SHAP
# ═══════════════════════════════════════════════════════════════════════════════
def plot_shap(X_test, base_models):
    # Use Random Forest (TreeExplainer supports multiclass RF, not GBM)
    model   = base_models["rf"]
    X_samp  = X_test.sample(n=min(2000, len(X_test)), random_state=SEED)
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_samp)

    # Handle both old (list) and new (3D array) SHAP output formats
    if isinstance(shap_values, list):
        sv_high = shap_values[2]
    else:
        sv_high = shap_values[:, :, 2]

    fig = plt.figure(figsize=(12, 9))
    shap.summary_plot(sv_high, X_samp, show=False, max_display=18)
    plt.title("SHAP Summary — High Risk Class\n(Random Forest base learner)",
              fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_shap_beeswarm_highrisk.png")
    plt.close()
    print("  Saved: 08_shap_beeswarm_highrisk.png")

    fig = plt.figure(figsize=(10, 8))
    shap.summary_plot(sv_high, X_samp, plot_type="bar",
                      show=False, max_display=18)
    plt.title("SHAP Feature Importance — High Risk Class",
              fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "09_shap_bar_highrisk.png")
    plt.close()
    print("  Saved: 09_shap_bar_highrisk.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 10 — Calibration curves
# ═══════════════════════════════════════════════════════════════════════════════
def plot_calibration(preds):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Calibration Curves (Reliability Diagrams) — Stacked Ensemble",
                 fontsize=14, fontweight="bold")

    for i, (cls, ax) in enumerate(zip(CLASSES, axes)):
        y_bin  = (preds["y_true"] == i).astype(int)
        y_prob = preds[f"prob_{cls.lower()}"]

        frac_pos, mean_pred = calibration_curve(y_bin, y_prob, n_bins=10)

        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Perfect calibration")
        ax.plot(mean_pred, frac_pos, "o-", color=list(COLORS.values())[i],
                lw=2, markersize=6, label="Model")
        ax.fill_between(mean_pred, frac_pos, mean_pred,
                        alpha=0.1, color=list(COLORS.values())[i])
        ax.set_title(f"{cls} Risk")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.legend(frameon=False, fontsize=9)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "10_calibration_curves.png")
    plt.close()
    print("  Saved: 10_calibration_curves.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 11 — Threshold analysis (High risk class)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_threshold_analysis(preds):
    y_bin  = (preds["y_true"] == 2).astype(int)   # High risk = class 2
    y_prob = preds["prob_high"]

    thresholds  = np.linspace(0.1, 0.9, 80)
    precisions  = []
    recalls     = []
    f1s         = []
    flagged_pct = []

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        precisions.append(precision_score(y_bin, y_pred, zero_division=0))
        recalls.append(recall_score(y_bin, y_pred, zero_division=0))
        f1s.append(f1_score(y_bin, y_pred, zero_division=0))
        flagged_pct.append(y_pred.mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Threshold Analysis — High Risk Class", fontsize=14, fontweight="bold")

    ax1.plot(thresholds, precisions, lw=2, color="#1A5276", label="Precision")
    ax1.plot(thresholds, recalls,    lw=2, color="#E67E22", label="Recall")
    ax1.plot(thresholds, f1s,        lw=2, color="#1E8449", label="F1")
    ax1.axvline(0.40, color="red", ls="--", lw=1.5, alpha=0.7, label="Default (0.40)")
    ax1.set_xlabel("Decision threshold")
    ax1.set_ylabel("Score")
    ax1.set_title("Precision / Recall / F1 vs Threshold")
    ax1.legend(frameon=False, fontsize=9)
    ax1.set_xlim(0.1, 0.9); ax1.set_ylim(0, 1.05)

    ax2.plot(thresholds, [f * 100 for f in flagged_pct],
             lw=2, color="#C0392B")
    ax2.axvline(0.40, color="red", ls="--", lw=1.5, alpha=0.7, label="Default (0.40)")
    ax2.set_xlabel("Decision threshold")
    ax2.set_ylabel("% Claims flagged for review")
    ax2.set_title("% Claims Sent to Manual Review")
    ax2.legend(frameon=False, fontsize=9)
    ax2.set_xlim(0.1, 0.9)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "11_threshold_analysis.png")
    plt.close()
    print("  Saved: 11_threshold_analysis.png")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Claim Risk — Generating Visualisations")
    print("=" * 55)

    df, X, y, X_train, X_test, y_train, y_test, base_models, meta_learner, preds = load_all()

    print("\n[EDA]")
    plot_class_dist(df)
    plot_feature_distributions(df)
    plot_correlation(df)

    print("\n[Model Evaluation]")
    plot_f1_comparison(X_test, y_test, base_models, meta_learner)
    plot_confusion_matrix(preds)
    plot_roc_curves(preds)
    plot_per_class_metrics(preds)

    print("\n[Explainability]")
    plot_shap(X_test, base_models)

    print("\n[Calibration & Threshold]")
    plot_calibration(preds)
    plot_threshold_analysis(preds)

    print(f"\nAll figures saved → {FIG_DIR}")


if __name__ == "__main__":
    main()
