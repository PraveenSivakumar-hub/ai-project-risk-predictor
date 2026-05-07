"""
Full Pipeline Execution Script
===============================
Runs the complete AI-ProjectScope pipeline from data generation
through model evaluation in a single command.

Usage:
    python notebooks/full_pipeline.py

Author: Praveena Sivakumar
"""

import os
import sys
import time

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
os.chdir(project_root)


def main():
    """Execute the full pipeline."""
    start = time.time()

    print("╔══════════════════════════════════════════════════════╗")
    print("║   AI-ProjectScope: Full Pipeline Execution          ║")
    print("║   ML for Intelligent Project Risk Assessment        ║")
    print("╚══════════════════════════════════════════════════════╝")

    # ── Step 1: Generate Dataset ──────────────────────────
    print("\n" + "="*55)
    print("STEP 1/3: Dataset Generation")
    print("="*55)
    from data.generate_dataset import generate_project_dataset
    df = generate_project_dataset()
    df.to_csv("data/project_dataset.csv", index=False)
    print("✓ Dataset saved to data/project_dataset.csv")

    # ── Step 2: Exploratory Data Analysis ─────────────────
    print("\n" + "="*55)
    print("STEP 2/3: Exploratory Data Analysis")
    print("="*55)
    from src.eda_analysis import run_full_eda
    run_full_eda()

    # ── Step 3: Model Training & Evaluation ───────────────
    print("\n" + "="*55)
    print("STEP 3/3: Model Training & Evaluation")
    print("="*55)
    from src.model_training import run_training_pipeline
    results = run_training_pipeline()

    # ── Summary ───────────────────────────────────────────
    elapsed = time.time() - start
    print("\n╔══════════════════════════════════════════════════════╗")
    print(f"║   Pipeline complete in {elapsed:.1f} seconds!                ║")
    print("║                                                      ║")
    print("║   Outputs:                                           ║")
    print("║   • data/project_dataset.csv                         ║")
    print("║   • results/figures/ (8 visualisations)              ║")
    print("║   • models/ (5 trained classifiers)                  ║")
    print("╚══════════════════════════════════════════════════════╝")


if __name__ == "__main__":
    main()
