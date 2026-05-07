"""
Exploratory Data Analysis (EDA) Module
=======================================
Generates comprehensive statistical analysis and publication-quality
visualisations for the project risk dataset.

Author: Praveena Sivakumar
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import warnings
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────
# Plot styling for publication-quality figures
# ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.figsize": (12, 8),
    "figure.dpi": 150,
    "font.size": 11,
    "font.family": "sans-serif",
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 16,
})

# Colour palette: accessible and professional
PALETTE = {"Success": "#2ecc71", "Challenged": "#f39c12", "Failed": "#e74c3c"}
FIG_DIR = "results/figures"


def ensure_output_dir():
    """Create output directory if it doesn't exist."""
    os.makedirs(FIG_DIR, exist_ok=True)


def plot_outcome_distribution(df):
    """
    Plot 1: Target variable distribution with counts and percentages.
    Shows class balance/imbalance for modelling considerations.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Count plot
    counts = df["project_outcome"].value_counts()
    order = ["Success", "Challenged", "Failed"]
    colors = [PALETTE[o] for o in order]

    bars = axes[0].bar(order, [counts[o] for o in order], color=colors, edgecolor="white", linewidth=1.5)
    for bar, o in zip(bars, order):
        height = bar.get_height()
        pct = height / len(df) * 100
        axes[0].text(bar.get_x() + bar.get_width()/2., height + 10,
                     f"{height}\n({pct:.1f}%)", ha="center", va="bottom", fontweight="bold")
    axes[0].set_title("Project Outcome Distribution", fontweight="bold")
    axes[0].set_ylabel("Number of Projects")
    axes[0].set_ylim(0, max(counts) * 1.2)

    # Pie chart
    axes[1].pie([counts[o] for o in order], labels=order, colors=colors,
                autopct="%1.1f%%", startangle=90, explode=(0.05, 0, 0.05),
                textprops={"fontsize": 12, "fontweight": "bold"})
    axes[1].set_title("Outcome Proportions", fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/outcome_distribution.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: outcome_distribution.png")


def plot_correlation_heatmap(df):
    """
    Plot 2: Correlation heatmap of numerical features.
    Identifies multicollinearity and feature relationships.
    """
    num_df = df.select_dtypes(include=[np.number])
    corr = num_df.corr()

    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
                ax=ax)
    ax.set_title("Feature Correlation Matrix", fontweight="bold", pad=20)

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/correlation_heatmap.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: correlation_heatmap.png")


def plot_feature_distributions(df):
    """
    Plot 3: Distribution of key numerical features grouped by outcome.
    Uses violin plots for rich distributional information.
    """
    features = [
        "budget_utilisation_pct", "team_experience_years",
        "stakeholder_engagement_score", "scope_changes_per_quarter",
        "on_schedule_completion_pct", "defect_rate_per_1k"
    ]
    titles = [
        "Budget Utilisation (%)", "Team Experience (Years)",
        "Stakeholder Engagement", "Scope Changes / Quarter",
        "On-Schedule Completion (%)", "Defect Rate (per 1K)"
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    order = ["Success", "Challenged", "Failed"]
    for i, (feat, title) in enumerate(zip(features, titles)):
        sns.violinplot(data=df, x="project_outcome", y=feat,
                       order=order, palette=PALETTE, ax=axes[i],
                       inner="box", linewidth=1.2)
        axes[i].set_title(title, fontweight="bold")
        axes[i].set_xlabel("")
        axes[i].set_ylabel("")

    fig.suptitle("Feature Distributions by Project Outcome",
                 fontweight="bold", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/feature_distributions.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: feature_distributions.png")


def plot_methodology_analysis(df):
    """
    Plot 4: Impact of project methodology on outcomes.
    Stacked bar chart showing success rates per methodology.
    """
    ct = pd.crosstab(df["methodology"], df["project_outcome"], normalize="index") * 100
    order = ["Agile", "Hybrid", "Kanban", "Waterfall"]
    ct = ct.reindex(order)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Stacked bar chart
    ct[["Success", "Challenged", "Failed"]].plot(
        kind="bar", stacked=True, ax=axes[0],
        color=[PALETTE["Success"], PALETTE["Challenged"], PALETTE["Failed"]],
        edgecolor="white", linewidth=1
    )
    axes[0].set_title("Outcome Distribution by Methodology", fontweight="bold")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_xlabel("Methodology")
    axes[0].legend(title="Outcome", bbox_to_anchor=(1.02, 1))
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].set_ylim(0, 105)

    # Success rate comparison
    success_rates = ct["Success"].sort_values(ascending=True)
    colors = ["#3498db"] * len(success_rates)
    colors[-1] = "#2ecc71"  # highlight the best

    bars = axes[1].barh(success_rates.index, success_rates.values, color=colors,
                         edgecolor="white", linewidth=1.5, height=0.6)
    for bar in bars:
        width = bar.get_width()
        axes[1].text(width + 0.5, bar.get_y() + bar.get_height()/2.,
                     f"{width:.1f}%", ha="left", va="center", fontweight="bold")
    axes[1].set_title("Success Rate by Methodology", fontweight="bold")
    axes[1].set_xlabel("Success Rate (%)")
    axes[1].set_xlim(0, max(success_rates) * 1.2)

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/methodology_vs_outcome.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: methodology_vs_outcome.png")


def perform_statistical_tests(df):
    """
    Conduct statistical significance tests:
    - Chi-square test: methodology vs outcome (categorical × categorical)
    - ANOVA: team experience across outcome groups (numerical × categorical)
    - T-test: budget utilisation between Success and Failed groups

    Returns
    -------
    dict : test results with statistics and p-values
    """
    results = {}

    # 1. Chi-square test: Is methodology significantly associated with outcome?
    contingency = pd.crosstab(df["methodology"], df["project_outcome"])
    chi2, p_val, dof, expected = stats.chi2_contingency(contingency)
    results["chi_square_methodology"] = {
        "test": "Chi-Square Test of Independence",
        "variables": "methodology × project_outcome",
        "statistic": round(chi2, 3),
        "p_value": round(p_val, 6),
        "degrees_of_freedom": dof,
        "significant": p_val < 0.05
    }

    # 2. One-way ANOVA: Does team experience differ across outcomes?
    groups = [group["team_experience_years"].dropna()
              for _, group in df.groupby("project_outcome")]
    f_stat, p_val = stats.f_oneway(*groups)
    results["anova_experience"] = {
        "test": "One-Way ANOVA",
        "variable": "team_experience_years across outcomes",
        "f_statistic": round(f_stat, 3),
        "p_value": round(p_val, 6),
        "significant": p_val < 0.05
    }

    # 3. Independent t-test: Budget utilisation between Success and Failed
    success_budget = df[df["project_outcome"] == "Success"]["budget_utilisation_pct"]
    failed_budget = df[df["project_outcome"] == "Failed"]["budget_utilisation_pct"]
    t_stat, p_val = stats.ttest_ind(success_budget, failed_budget)
    results["ttest_budget"] = {
        "test": "Independent Samples T-Test",
        "comparison": "budget_utilisation: Success vs Failed",
        "t_statistic": round(t_stat, 3),
        "p_value": round(p_val, 6),
        "significant": p_val < 0.05
    }

    # Print results
    print("\n" + "="*60)
    print("STATISTICAL TEST RESULTS")
    print("="*60)
    for name, result in results.items():
        print(f"\n{result['test']}:")
        for k, v in result.items():
            if k != "test":
                print(f"  {k}: {v}")

    return results


def generate_summary_statistics(df):
    """Print comprehensive summary statistics for the dataset."""
    print("\n" + "="*60)
    print("DATASET SUMMARY STATISTICS")
    print("="*60)

    print(f"\nTotal projects: {len(df)}")
    print(f"Features: {df.shape[1] - 2}")  # exclude id and target

    print("\n--- Outcome Distribution ---")
    for outcome, count in df["project_outcome"].value_counts().items():
        print(f"  {outcome}: {count} ({count/len(df)*100:.1f}%)")

    print("\n--- Numerical Feature Summary ---")
    num_cols = df.select_dtypes(include=[np.number]).columns
    print(df[num_cols].describe().round(2).to_string())

    print("\n--- Categorical Feature Breakdown ---")
    for col in ["methodology", "industry_sector", "complexity_level", "risk_category"]:
        print(f"\n  {col}:")
        for val, count in df[col].value_counts().items():
            print(f"    {val}: {count} ({count/len(df)*100:.1f}%)")


def run_full_eda(data_path="data/project_dataset.csv"):
    """Execute the complete EDA pipeline."""
    print("="*60)
    print("EXPLORATORY DATA ANALYSIS — AI-ProjectScope")
    print("="*60)

    ensure_output_dir()
    df = pd.read_csv(data_path)

    print("\n📊 Generating summary statistics...")
    generate_summary_statistics(df)

    print("\n📈 Creating visualisations...")
    plot_outcome_distribution(df)
    plot_correlation_heatmap(df)
    plot_feature_distributions(df)
    plot_methodology_analysis(df)

    print("\n🔬 Running statistical tests...")
    results = perform_statistical_tests(df)

    print("\n✅ EDA complete! Figures saved to: results/figures/")
    return results


if __name__ == "__main__":
    run_full_eda()
