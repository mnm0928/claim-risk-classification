"""
generate_data.py
────────────────
Generates a synthetic insurance claim risk dataset (~80,000 rows).

Risk classes (target):
  0 — Low risk    (~50%): routine claims, fast resolution
  1 — Medium risk (~30%): moderate complexity, some flags
  2 — High risk   (~20%): fraud indicators, large amounts, disputes

Features cover claimant profile, claim characteristics, policy details,
and behavioural signals — all grounded in real-world claims processing.

Run:
    python src/generate_data.py
Output:
    data/claim_risk.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N    = 80_000
rng  = np.random.default_rng(SEED)


def generate_dataset(n: int = N) -> pd.DataFrame:

    # ── Latent risk segment ───────────────────────────────────────────────────
    risk_seg = rng.choice([0, 1, 2], size=n, p=[0.50, 0.30, 0.20])

    # ── Claimant profile ──────────────────────────────────────────────────────
    age = np.clip(rng.normal(42, 14, n), 18, 85).astype(int)

    # Fix: vectorise properly
    means_yc = np.array([8, 4, 2])[risk_seg]
    years_as_customer = np.clip(rng.normal(means_yc, 2.5, n), 0.1, 30).round(1)


    means_pc = np.array([0.5, 1.4, 3.2])[risk_seg]
    prior_claims = rng.poisson(means_pc).astype(int)

    prior_rejected = np.clip(
        rng.binomial(prior_claims, np.array([0.02, 0.08, 0.22])[risk_seg]),
        0, prior_claims
    )

    # ── Claim characteristics ─────────────────────────────────────────────────
    # Claim amount — high risk skewed toward larger amounts
    amount_means = np.array([3500, 9000, 22000])[risk_seg]
    claim_amount = np.clip(
        rng.lognormal(np.log(amount_means), np.array([0.6, 0.8, 1.1])[risk_seg]),
        100, 500_000
    ).round(2)

    claim_type = rng.choice(
        ["property_damage", "bodily_injury", "theft", "liability", "medical"],
        size=n,
        p=[0.35, 0.25, 0.15, 0.15, 0.10]
    )

    # Days between incident and report — longer = more suspicious
    report_delay_days = np.clip(
        rng.exponential(np.array([2, 6, 18])[risk_seg]),
        0, 180
    ).astype(int)

    # Number of parties involved
    num_parties = rng.choice([1, 2, 3, 4], size=n, p=[0.55, 0.28, 0.12, 0.05])

    # Third-party representation (lawyer involved?)
    legal_rep_prob = np.array([0.03, 0.14, 0.38])[risk_seg]
    has_legal_rep = rng.binomial(1, legal_rep_prob).astype(int)

    # Claim submitted on weekend
    weekend_submission = rng.binomial(1, np.array([0.25, 0.32, 0.45])[risk_seg]).astype(int)

    # Supporting documents submitted
    docs_submitted = rng.choice([0, 1, 2, 3], size=n,
                                p=[0.05, 0.20, 0.45, 0.30])
    docs_submitted = np.where(risk_seg == 2,
                              np.maximum(0, docs_submitted - 1), docs_submitted)

    # ── Policy details ────────────────────────────────────────────────────────
    policy_type = rng.choice(
        ["comprehensive", "third_party", "basic"],
        size=n, p=[0.45, 0.35, 0.20]
    )

    premium_annual = np.clip(
        rng.normal(np.array([1800, 1200, 900])[risk_seg], 400, n),
        200, 6000
    ).round(2)

    # Coverage limit
    coverage_limit = rng.choice(
        [50_000, 100_000, 250_000, 500_000],
        size=n, p=[0.20, 0.45, 0.25, 0.10]
    )

    # Months since policy started
    policy_age_months = np.clip(
        rng.normal(np.array([36, 18, 8])[risk_seg], 12, n),
        1, 120
    ).astype(int)

    # ── Behavioural signals ───────────────────────────────────────────────────
    # Number of address changes in last 2 years
    address_changes = rng.poisson(np.array([0.1, 0.4, 1.2])[risk_seg]).astype(int)

    # Inconsistencies flagged during intake
    inconsistency_flags = rng.poisson(np.array([0.05, 0.3, 1.1])[risk_seg]).astype(int)
    inconsistency_flags = np.clip(inconsistency_flags, 0, 5)

    # Time to respond to adjuster queries (days) — high risk = slower
    adjuster_response_days = np.clip(
        rng.exponential(np.array([1.5, 4.0, 9.0])[risk_seg]),
        0, 60
    ).round(1)

    # ── Target ───────────────────────────────────────────────────────────────
    # Add noise: some mislabelled examples to keep it realistic
    true_risk = risk_seg.copy()
    noise_mask = rng.random(n) < 0.05
    true_risk[noise_mask] = rng.choice([0, 1, 2], size=noise_mask.sum())
    risk_label = true_risk  # 0=low, 1=medium, 2=high

    # ── Assemble ─────────────────────────────────────────────────────────────
    df = pd.DataFrame({
        "claim_id":               [f"CLM{i:07d}" for i in range(n)],
        "age":                    age,
        "years_as_customer":      years_as_customer,
        "prior_claims":           prior_claims,
        "prior_rejected":         prior_rejected,
        "claim_amount":           claim_amount,
        "claim_type":             claim_type,
        "report_delay_days":      report_delay_days,
        "num_parties":            num_parties,
        "has_legal_rep":          has_legal_rep,
        "weekend_submission":     weekend_submission,
        "docs_submitted":         docs_submitted,
        "policy_type":            policy_type,
        "premium_annual":         premium_annual,
        "coverage_limit":         coverage_limit,
        "policy_age_months":      policy_age_months,
        "address_changes":        address_changes,
        "inconsistency_flags":    inconsistency_flags,
        "adjuster_response_days": adjuster_response_days,
        "risk_label":             risk_label,
    })

    return df


if __name__ == "__main__":
    out = Path(__file__).parent.parent / "data" / "claim_risk.csv"
    out.parent.mkdir(exist_ok=True)

    print("Generating synthetic claim risk dataset...")
    df = generate_dataset()

    dist = df["risk_label"].value_counts(normalize=True).sort_index()
    print(f"  Rows:  {len(df):,}")
    print(f"  Low risk:    {dist[0]:.1%}")
    print(f"  Medium risk: {dist[1]:.1%}")
    print(f"  High risk:   {dist[2]:.1%}")
    print(f"  Saved → {out}")

    df.to_csv(out, index=False)
