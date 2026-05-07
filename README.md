# AI-ProjectScope: Machine Learning for Intelligent Project Risk Assessment

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/code%20style-PEP8-brightgreen)](https://peps.python.org/pep-0008/)

> **A machine learning pipeline for predicting project success, risk classification, and budget overrun probability using real-world project management features.**

<p align="center">
  <img src="results/figures/model_comparison.png" alt="Model Comparison" width="700"/>
</p>

## Overview

This project applies supervised machine learning to the challenge of **project risk assessment** — predicting whether a software/IT project will succeed, face challenges, or fail based on measurable project characteristics. The system analyses 18 project features spanning team composition, methodology, budget, timeline, and stakeholder engagement to deliver actionable risk predictions.

**Motivation:** This work extends my MSc dissertation research on *"The Impact of Artificial Intelligence on Project Management"* (De Montfort University, 2024) by building a practical, data-driven prediction system that demonstrates how AI can augment project managers' decision-making capabilities.

## Key Results

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | **75.7%** | 0.758 | 0.757 | 0.754 | 0.916 |
| Random Forest | 70.7% | 0.704 | 0.707 | 0.693 | 0.878 |
| Support Vector Machine | 70.0% | 0.711 | 0.700 | 0.692 | 0.870 |
| Gradient Boosting | 69.7% | 0.698 | 0.697 | 0.689 | 0.861 |
| K-Nearest Neighbors | 54.7% | 0.541 | 0.547 | 0.524 | 0.696 |

> **Best Model:** Logistic Regression with 75.7% accuracy and 0.916 AUC-ROC score across 3 outcome classes.

## Top Risk Predictors (Feature Importance)

The analysis revealed five dominant features driving project outcomes:

1. **Budget Utilisation Rate** — Projects exceeding 90% budget utilisation are significantly more likely to fail
2. **Team Experience Score** — Average years of experience is the strongest team-level predictor
3. **Stakeholder Engagement Index** — Low engagement correlates with increased failure risk
4. **Scope Change Frequency** — More than 5 scope changes per quarter signals high risk
5. **Methodology Type** — Agile projects show notably lower failure rates than Waterfall

## Project Structure

```
ai-project-risk-predictor/
│
├── data/
│   ├── generate_dataset.py        # Synthetic dataset generation with realistic distributions
│   └── project_dataset.csv        # Generated dataset (1,500 projects × 18 features)
│
├── src/
│   ├── data_preprocessing.py      # Data cleaning, encoding, feature engineering
│   ├── eda_analysis.py            # Exploratory data analysis with statistical tests
│   ├── model_training.py          # Model training pipeline (5 classifiers)
│   └── model_evaluation.py        # Evaluation metrics, confusion matrices, ROC curves
│
├── notebooks/
│   └── full_pipeline.py           # End-to-end pipeline execution script
│
├── models/                        # Saved trained models (.pkl)
├── results/
│   └── figures/                   # All generated visualisations
│
├── requirements.txt
├── LICENSE
└── README.md
```

## Technical Stack

| Category | Tools |
|----------|-------|
| **Language** | Python 3.9+ |
| **Data Manipulation** | Pandas, NumPy |
| **Visualisation** | Matplotlib, Seaborn |
| **Machine Learning** | scikit-learn (Random Forest, Gradient Boosting, SVM, Logistic Regression, KNN) |
| **Statistical Analysis** | SciPy (chi-square, t-tests, ANOVA), Pandas profiling |
| **Model Persistence** | joblib |

## Installation & Usage

### 1. Clone the repository
```bash
git clone https://github.com/praveena-sivakumar/ai-project-risk-predictor.git
cd ai-project-risk-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate dataset and run full pipeline
```bash
# Step 1: Generate the synthetic dataset
python data/generate_dataset.py

# Step 2: Run exploratory data analysis
python src/eda_analysis.py

# Step 3: Train and evaluate models
python src/model_training.py

# Or run everything at once:
python notebooks/full_pipeline.py
```

## Methodology

### Data Generation
The dataset simulates **1,500 IT/software projects** with realistic feature distributions derived from industry benchmarks (Standish Group CHAOS Report, PMI Pulse of the Profession). Features include both numerical (budget, team size, duration) and categorical (methodology, industry sector, risk category) variables.

### Preprocessing Pipeline
- Missing value imputation (median for numerical, mode for categorical)
- One-hot encoding for categorical features
- Standard scaling for numerical features
- Train/test split (80/20) with stratification on the target variable

### Model Selection & Tuning
Five classifiers were evaluated using 5-fold stratified cross-validation. Hyperparameter tuning was performed via `GridSearchCV` for the top-2 models (Random Forest, Gradient Boosting).

### Evaluation Framework
- Classification metrics: accuracy, precision, recall, F1-score (weighted)
- ROC-AUC curves for multi-class discrimination
- Confusion matrices with normalised counts
- Feature importance analysis (MDI for tree-based models, permutation importance for others)
- Statistical significance testing between model performances

## Visualisations

The pipeline generates 8 publication-quality figures:

| Figure | Description |
|--------|-------------|
| `outcome_distribution.png` | Class balance analysis |
| `correlation_heatmap.png` | Feature correlation matrix |
| `feature_distributions.png` | Distribution of key numerical features by outcome |
| `methodology_vs_outcome.png` | Project methodology impact analysis |
| `feature_importance.png` | Top-15 predictive features |
| `confusion_matrices.png` | Side-by-side confusion matrices for all models |
| `roc_curves.png` | Multi-class ROC curves |
| `model_comparison.png` | Comparative performance bar chart |

## Skills Demonstrated

- **Data Science Pipeline**: End-to-end ML workflow from data generation to model evaluation
- **Python Programming**: Modular, well-documented, PEP8-compliant code
- **Statistical Analysis**: Hypothesis testing, correlation analysis, distribution analysis
- **Machine Learning**: Multi-class classification, cross-validation, hyperparameter tuning
- **Data Visualisation**: Publication-ready figures with Matplotlib/Seaborn
- **Domain Knowledge**: Project management principles applied to ML feature engineering

## Future Work

- [ ] Deploy as a web application using Streamlit for real-time risk scoring
- [ ] Integrate NLP analysis of project documentation for risk signal extraction
- [ ] Implement SHAP values for model interpretability
- [ ] Extend to time-series prediction of project health trajectory
- [ ] Validate with real-world project data from open-source repositories

## Author

**Praveena Sivakumar**
- MSc Project Management — De Montfort University, Leicester, UK (2024)
- BCA (Computer Applications) — Stella Maris College, Chennai, India (2023)
- Email: praveenasivakumar1517@gmail.com
- LinkedIn: [linkedin.com/in/praveena-sivakumar](https://www.linkedin.com/in/praveena-sivakumar)

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Acknowledgements

- Standish Group CHAOS Report for project management industry benchmarks
- PMI Pulse of the Profession for methodology success rate statistics
- scikit-learn documentation and community
