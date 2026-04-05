"""
features.py
───────────
Feature engineering for the claim risk classification project.

Engineered features:
  claim_to_premium_ratio    — claim relative to what they pay → financial motive signal
  rejection_rate            — prior rejected / prior total claims → history of bad claims
  amount_per_party          — claim split across parties → inflated multi-party indicator
  delay_x_inconsistency     — interaction: late + inconsistent = stronger fraud signal
  docs_gap                  — expected docs (3) minus submitted → missing evidence flag
  customer_risk_score       — composite: recency × prior claims × inconsistencies
  log_claim_amount          — log-transform to reduce skew
  log_report_delay          — log-transform for heavy-tailed delay distribution
"""

import pandas as pd
import numpy as np
from pathlib import Path

CATEGORICAL_COLS = ["claim_type", "policy_type"]
DROP_COLS        = ["claim_id"]
TARGET_COL       = "risk_label"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Ratio of claim to annual premium — financial stress signal
    df["claim_to_premium_ratio"] = df["claim_amount"] / (df["premium_annual"] + 1)

    # Historical rejection rate — bad claims history
    df["rejection_rate"] = df["prior_rejected"] / (df["prior_claims"] + 1)

    # Claim per party — inflated multi-party claims
    df["amount_per_party"] = df["claim_amount"] / df["num_parties"]

    # Interaction: late AND inconsistent is a stronger signal than either alone
    df["delay_x_inconsistency"] = df["report_delay_days"] * df["inconsistency_flags"]

    # Missing documents (expected 3 max)
    df["docs_gap"] = np.maximum(0, 3 - df["docs_submitted"])

    # Composite risk score: new customer + many claims + inconsistencies
    df["customer_risk_score"] = (
        (1 / (df["years_as_customer"] + 1)) *
        (df["prior_claims"] + 1) *
        (df["inconsistency_flags"] + 1)
    )

    # Log transforms for skewed distributions
    df["log_claim_amount"]  = np.log1p(df["claim_amount"])
    df["log_report_delay"]  = np.log1p(df["report_delay_days"])
    df["log_adjuster_resp"] = np.log1p(df["adjuster_response_days"])

    return df


def prepare_features(df: pd.DataFrame) -> tuple:
    df = engineer_features(df)

    y = df[TARGET_COL].values
    df = df.drop(columns=DROP_COLS + [TARGET_COL], errors="ignore")

    # One-hot encode categoricals
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=False)

    # Ensure all columns are numeric
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype) == "category":
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    X = df.astype(float)
    return X, y


def get_feature_names(df: pd.DataFrame) -> list:
    df = engineer_features(df)
    df = df.drop(columns=DROP_COLS + [TARGET_COL], errors="ignore")
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=False)
    return list(df.columns)


if __name__ == "__main__":
    data_path = Path(__file__).parent.parent / "data" / "claim_risk.csv"
    df = pd.read_csv(data_path)
    X, y = prepare_features(df)
    print(f"Feature matrix: {X.shape}")
    print(f"Features ({len(X.columns)}):")
    for f in X.columns:
        print(f"  {f}")
