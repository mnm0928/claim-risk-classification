"""
train.py
────────
Builds a stacked ensemble for multi-class claim risk classification:

  Base learners (level-0):
    • Gradient Boosting  (GBM)
    • Random Forest      (RF)
    • Logistic Regression (LR) — scaled

  Meta-learner (level-1):
    • Logistic Regression trained on out-of-fold base learner predictions

Stacking procedure:
  1. Split train into K folds
  2. For each fold: train base learners on K-1 folds, predict on held-out fold
  3. Stack out-of-fold predictions → meta-feature matrix
  4. Train meta-learner on meta-feature matrix
  5. For test: base learners predict on full test set → meta-learner produces final output

Outputs:
  outputs/models/      — all saved models
  outputs/             — results_summary.csv, oof_predictions.csv
"""

import warnings
warnings.filterwarnings("ignore")

import pickle
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble         import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model     import LogisticRegression
from sklearn.model_selection  import StratifiedKFold, train_test_split
from sklearn.preprocessing    import StandardScaler
from sklearn.pipeline         import Pipeline
from sklearn.metrics          import (f1_score, classification_report,
                                      roc_auc_score, accuracy_score)
from sklearn.calibration      import CalibratedClassifierCV

from features import prepare_features

SEED      = 42
N_FOLDS   = 5
TEST_SIZE = 0.20
MODEL_DIR = Path(__file__).parent.parent / "outputs" / "models"
OUT_DIR   = Path(__file__).parent.parent / "outputs"
DATA_PATH = Path(__file__).parent.parent / "data"  / "claim_risk.csv"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
CLASSES = ["Low", "Medium", "High"]


# ── Base learner definitions ──────────────────────────────────────────────────
def make_base_learners():
    gbm = GradientBoostingClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, min_samples_leaf=20,
        random_state=SEED
    )
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=10,
        n_jobs=-1, random_state=SEED
    )
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(C=0.5, max_iter=1000,
                                      random_state=SEED))
    ])
    return [("gbm", gbm), ("rf", rf), ("lr", lr)]


# ── Out-of-fold stacking ──────────────────────────────────────────────────────
def build_oof_features(X_train, y_train, base_learners):
    """
    Returns:
      oof_meta   : (n_train, n_learners * n_classes) out-of-fold predictions
      test_preds : list of (n_test, n_classes) arrays — one per base learner
                   (averaged across folds for the test set)
    """
    n_train   = X_train.shape[0]
    n_classes = len(np.unique(y_train))
    n_learners = len(base_learners)

    oof_meta    = np.zeros((n_train, n_learners * n_classes))
    # We'll accumulate test predictions across folds
    test_folds  = [[] for _ in range(n_learners)]

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        print(f"  Fold {fold+1}/{N_FOLDS}...")
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train[tr_idx],      y_train[val_idx]

        for i, (name, model) in enumerate(base_learners):
            model.fit(X_tr, y_tr)
            oof_preds = model.predict_proba(X_val)              # (n_val, n_classes)
            oof_meta[val_idx, i*n_classes:(i+1)*n_classes] = oof_preds
            test_folds[i].append(model.predict_proba(X_train)) # store full train prediction

    return oof_meta, test_folds


# ── Single-model baselines ────────────────────────────────────────────────────
def train_baselines(X_train, y_train, X_test, y_test):
    results = []
    models  = {}

    for name, model in make_base_learners():
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)

        f1_macro = f1_score(y_test, y_pred, average="macro")
        f1_weighted = f1_score(y_test, y_pred, average="weighted")
        acc = accuracy_score(y_test, y_pred)

        results.append({
            "model":        name,
            "f1_macro":     round(f1_macro, 4),
            "f1_weighted":  round(f1_weighted, 4),
            "accuracy":     round(acc, 4),
        })
        models[name] = model
        print(f"    F1 (macro): {f1_macro:.4f}")

    return results, models


# ── Stacked ensemble ──────────────────────────────────────────────────────────
def train_stacked_ensemble(X_train, y_train, X_test, y_test):
    print("\n  Building out-of-fold meta-features...")
    base_learners = make_base_learners()
    oof_meta, _ = build_oof_features(X_train, y_train, base_learners)

    # Re-train base learners on full training set
    print("  Re-training base learners on full train set...")
    trained_bases = []
    test_meta_parts = []
    n_classes = len(np.unique(y_train))

    for name, model in base_learners:
        model.fit(X_train, y_train)
        test_meta_parts.append(model.predict_proba(X_test))
        trained_bases.append((name, model))

    test_meta = np.hstack(test_meta_parts)  # (n_test, n_learners * n_classes)

    # Train meta-learner on OOF predictions
    print("  Training meta-learner (Logistic Regression)...")
    meta_learner = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(C=1.0, max_iter=1000,
                                      random_state=SEED))
    ])
    meta_learner.fit(oof_meta, y_train)

    # Evaluate stacked ensemble
    y_pred = meta_learner.predict(test_meta)
    y_prob = meta_learner.predict_proba(test_meta)

    f1_macro    = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")
    acc         = accuracy_score(y_test, y_pred)

    print(f"  Stacked Ensemble — F1 (macro): {f1_macro:.4f}")

    result = {
        "model":       "Stacked Ensemble (GBM+RF+LR → LR)",
        "f1_macro":    round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "accuracy":    round(acc, 4),
    }

    return result, trained_bases, meta_learner, oof_meta, test_meta, y_prob


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Claim Risk Classification — Stacked Ensemble")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)
    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    print(f"\nTrain: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    print(f"Class distribution (train): "
          f"Low={np.mean(y_train==0):.1%}, "
          f"Med={np.mean(y_train==1):.1%}, "
          f"High={np.mean(y_train==2):.1%}")

    # Baselines
    print("\n[1/2] Training individual baselines...")
    baseline_results, baseline_models = train_baselines(X_train, y_train, X_test, y_test)

    best_baseline_f1 = max(r["f1_macro"] for r in baseline_results)
    print(f"\n  Best single-model F1 (macro): {best_baseline_f1:.4f}")

    # Stacked ensemble
    print("\n[2/2] Building stacked ensemble...")
    ens_result, trained_bases, meta_learner, oof_meta, test_meta, y_prob = \
        train_stacked_ensemble(X_train, y_train, X_test, y_test)

    lift = (ens_result["f1_macro"] - best_baseline_f1) / best_baseline_f1 * 100
    print(f"\n  Lift over best baseline: +{lift:.1f}%")

    # Save models
    print("\nSaving models...")
    for name, model in baseline_models.items():
        with open(MODEL_DIR / f"{name}.pkl", "wb") as f:
            pickle.dump(model, f)

    for name, model in trained_bases:
        with open(MODEL_DIR / f"base_{name}.pkl", "wb") as f:
            pickle.dump(model, f)

    with open(MODEL_DIR / "meta_learner.pkl", "wb") as f:
        pickle.dump(meta_learner, f)

    # Save test predictions with probabilities
    pred_df = pd.DataFrame(
        y_prob, columns=["prob_low", "prob_medium", "prob_high"]
    )
    pred_df["y_true"]  = y_test
    pred_df["y_pred"]  = meta_learner.predict(test_meta)
    pred_df.to_csv(OUT_DIR / "test_predictions.csv", index=False)

    # Save OOF meta-features
    oof_df = pd.DataFrame(oof_meta)
    oof_df["y_true"] = y_train
    oof_df.to_csv(OUT_DIR / "oof_predictions.csv", index=False)

    # Results summary
    all_results = baseline_results + [ens_result]
    results_df  = pd.DataFrame(all_results)
    results_df.to_csv(OUT_DIR / "results_summary.csv", index=False)

    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(results_df.to_string(index=False))

    # Detailed report for best model
    y_pred_final = meta_learner.predict(test_meta)
    print("\nClassification Report (Stacked Ensemble):")
    print(classification_report(y_test, y_pred_final,
                                 target_names=["Low", "Medium", "High"]))
    print("\nDone. Run visualise.py to generate all plots.")


if __name__ == "__main__":
    main()
