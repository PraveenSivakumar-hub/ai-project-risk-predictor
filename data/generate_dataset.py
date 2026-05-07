"""
Dataset Generator for AI-ProjectScope
======================================
Generates a realistic synthetic dataset of 1,500 IT/software projects
with 18 features and a 3-class outcome variable (Success/Challenged/Failed).

Feature distributions are based on industry benchmarks:
- Standish Group CHAOS Report (project success rates)
- PMI Pulse of the Profession (methodology impact)

Author: Praveena Sivakumar
"""

import numpy as np
import pandas as pd
import os

# ──────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────
RANDOM_SEED = 42
N_PROJECTS = 1500

np.random.seed(RANDOM_SEED)


def generate_project_dataset(n=N_PROJECTS):
    """
    Generate a synthetic project management dataset.

    Parameters
    ----------
    n : int
        Number of projects to generate.

    Returns
    -------
    pd.DataFrame
        DataFrame with 18 features and 1 target column.
    """
    print(f"Generating dataset with {n} projects...")

    # ── Categorical Features ──────────────────────────────
    # Project methodology (Agile projects tend to succeed more)
    methodology = np.random.choice(
        ["Agile", "Waterfall", "Hybrid", "Kanban"],
        size=n,
        p=[0.40, 0.25, 0.25, 0.10]
    )

    # Industry sector
    industry = np.random.choice(
        ["IT/Software", "Finance", "Healthcare", "Manufacturing",
         "Education", "Government", "Retail"],
        size=n,
        p=[0.30, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10]
    )

    # Project complexity level
    complexity = np.random.choice(
        ["Low", "Medium", "High", "Very High"],
        size=n,
        p=[0.15, 0.35, 0.35, 0.15]
    )

    # Risk category assigned at project initiation
    risk_category = np.random.choice(
        ["Low", "Medium", "High"],
        size=n,
        p=[0.25, 0.45, 0.30]
    )

    # ── Numerical Features ────────────────────────────────
    # Team size (number of core team members)
    team_size = np.random.lognormal(mean=2.0, sigma=0.5, size=n).astype(int)
    team_size = np.clip(team_size, 3, 50)

    # Average team experience (years)
    team_experience = np.random.normal(loc=5.5, scale=2.5, size=n)
    team_experience = np.clip(team_experience, 0.5, 20.0).round(1)

    # Project duration (months)
    duration_months = np.random.lognormal(mean=2.3, sigma=0.6, size=n)
    duration_months = np.clip(duration_months, 1, 48).round(1)

    # Budget (in thousands of USD)
    budget_k = np.random.lognormal(mean=4.5, sigma=1.0, size=n)
    budget_k = np.clip(budget_k, 10, 5000).round(1)

    # Budget utilisation rate (percentage of budget used)
    budget_utilisation = np.random.beta(a=5, b=2, size=n) * 100
    budget_utilisation = np.clip(budget_utilisation, 30, 150).round(1)

    # Number of stakeholders
    n_stakeholders = np.random.poisson(lam=8, size=n)
    n_stakeholders = np.clip(n_stakeholders, 2, 30)

    # Stakeholder engagement index (1-10 scale)
    stakeholder_engagement = np.random.normal(loc=6.0, scale=2.0, size=n)
    stakeholder_engagement = np.clip(stakeholder_engagement, 1.0, 10.0).round(1)

    # Number of scope changes per quarter
    scope_changes = np.random.poisson(lam=3, size=n)
    scope_changes = np.clip(scope_changes, 0, 15)

    # Requirements clarity score (1-10)
    req_clarity = np.random.normal(loc=6.5, scale=1.8, size=n)
    req_clarity = np.clip(req_clarity, 1.0, 10.0).round(1)

    # Communication frequency (meetings per week)
    comm_frequency = np.random.choice(
        [1, 2, 3, 5, 7, 10],
        size=n,
        p=[0.10, 0.25, 0.30, 0.20, 0.10, 0.05]
    )

    # Technology stack maturity (1-10)
    tech_maturity = np.random.normal(loc=6.0, scale=2.0, size=n)
    tech_maturity = np.clip(tech_maturity, 1.0, 10.0).round(1)

    # Percentage of tasks completed on schedule
    on_schedule_pct = np.random.beta(a=4, b=3, size=n) * 100
    on_schedule_pct = np.clip(on_schedule_pct, 10, 100).round(1)

    # Defect rate (defects per 1000 lines of code or deliverables)
    defect_rate = np.random.exponential(scale=5.0, size=n)
    defect_rate = np.clip(defect_rate, 0, 40).round(1)

    # ── Target Variable: Project Outcome ──────────────────
    # Compute a latent "health score" from features, then classify
    # This ensures realistic correlations between features and outcome

    # Encode methodology effect
    method_score = np.where(methodology == "Agile", 1.5,
                   np.where(methodology == "Hybrid", 1.0,
                   np.where(methodology == "Kanban", 0.8, 0.0)))

    # Encode complexity penalty
    complex_penalty = np.where(complexity == "Very High", -2.0,
                      np.where(complexity == "High", -1.0,
                      np.where(complexity == "Medium", 0.0, 1.0)))

    # Compute health score (higher = more likely to succeed)
    health_score = (
        0.20 * (100 - budget_utilisation)     # lower utilisation is better
        + 0.18 * team_experience * 4           # more experience helps
        + 0.15 * stakeholder_engagement * 6    # engagement matters
        + 0.14 * (10 - scope_changes) * 4      # fewer changes is better
        + 0.10 * method_score * 20             # methodology effect
        + 0.08 * req_clarity * 5               # clear requirements help
        + 0.07 * on_schedule_pct * 0.4         # being on schedule helps
        + 0.05 * tech_maturity * 4             # mature tech helps
        + 0.03 * comm_frequency * 2            # communication helps
        + complex_penalty * 5                  # complexity hurts
        - 0.08 * defect_rate * 1.5             # defects hurt
        + np.random.normal(0, 2.5, size=n)     # moderate noise
    )

    # Classify into 3 outcomes based on percentile thresholds
    # Industry benchmarks: ~30% succeed, ~50% challenged, ~20% fail
    p30 = np.percentile(health_score, 20)
    p70 = np.percentile(health_score, 50)

    outcome = np.where(health_score > p70, "Success",
              np.where(health_score > p30, "Challenged", "Failed"))

    # ── Assemble DataFrame ────────────────────────────────
    df = pd.DataFrame({
        "project_id": [f"PRJ-{str(i+1).zfill(4)}" for i in range(n)],
        "methodology": methodology,
        "industry_sector": industry,
        "complexity_level": complexity,
        "risk_category": risk_category,
        "team_size": team_size,
        "team_experience_years": team_experience,
        "duration_months": duration_months,
        "budget_thousand_usd": budget_k,
        "budget_utilisation_pct": budget_utilisation,
        "num_stakeholders": n_stakeholders,
        "stakeholder_engagement_score": stakeholder_engagement,
        "scope_changes_per_quarter": scope_changes,
        "requirements_clarity_score": req_clarity,
        "communication_freq_weekly": comm_frequency,
        "tech_stack_maturity": tech_maturity,
        "on_schedule_completion_pct": on_schedule_pct,
        "defect_rate_per_1k": defect_rate,
        "project_outcome": outcome
    })

    # Introduce ~2% missing values randomly for realism
    for col in ["team_experience_years", "stakeholder_engagement_score",
                "requirements_clarity_score", "tech_stack_maturity"]:
        mask = np.random.random(n) < 0.02
        df.loc[mask, col] = np.nan

    print(f"Dataset shape: {df.shape}")
    print(f"\nOutcome distribution:")
    print(df["project_outcome"].value_counts())
    print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

    return df


if __name__ == "__main__":
    # Generate and save
    df = generate_project_dataset()

    output_path = os.path.join(os.path.dirname(__file__), "project_dataset.csv")
    df.to_csv(output_path, index=False)
    print(f"\nDataset saved to: {output_path}")
    print(f"First 5 rows:\n{df.head()}")
