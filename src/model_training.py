"""
Model Training & Evaluation Module
====================================
Trains 5 machine learning classifiers, performs hyperparameter tuning,
generates evaluation metrics, and produces publication-quality figures.

Models: Random Forest, Gradient Boosting, SVM, Logistic Regression, KNN

Author: Praveena Sivakumar
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize
import joblib
import os
import time
import warnings
warnings.filterwarnings("ignore")

# Import project modules
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_preprocessing import load_data, clean_data, engineer_features, encode_and_scale

# ──────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────
FIG_DIR = "results/figures"
MODEL_DIR = "models"
RANDOM_STATE = 42
CV_FOLDS = 5

PALETTE = {"Success": "#2ecc71", "Challenged": "#f39c12", "Failed": "#e74c3c"}

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "font.family": "sans-serif",
})


def get_models():
    """
    Define the 5 classifiers to evaluate.

    Returns dict of {name: model} pairs.
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=7, weights="distance"
        ),
        "Support Vector Machine": SVC(
            kernel="rbf", probability=True, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_split=5,
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            random_state=RANDOM_STATE
        ),
    }
    return models


def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names, label_encoder):
    """
    Train all models, evaluate with cross-validation, and collect metrics.

    Returns
    -------
    results : dict
        Comprehensive results for each model.
    """
    models = get_models()
    results = {}
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    print("\n" + "="*70)
    print("MODEL TRAINING & EVALUATION")
    print("="*70)

    for name, model in models.items():
        print(f"\n{'─'*50}")
        print(f"Training: {name}")
        print(f"{'─'*50}")

        start_time = time.time()

        # Cross-validation scores
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                     scoring="accuracy", n_jobs=-1)
        print(f"  CV Accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

        # Fit on full training set
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

        # Compute metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted")
        rec = recall_score(y_test, y_pred, average="weighted")
        f1 = f1_score(y_test, y_pred, average="weighted")

        # AUC-ROC (one-vs-rest for multi-class)
        auc_roc = None
        if y_proba is not None:
            y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
            auc_roc = roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="weighted")

        train_time = time.time() - start_time

        results[name] = {
            "model": model,
            "cv_scores": cv_scores,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "auc_roc": auc_roc,
            "train_time": train_time,
            "confusion_matrix": confusion_matrix(y_test, y_pred),
        }

        print(f"  Test Accuracy:  {acc:.3f}")
        print(f"  Precision:      {prec:.3f}")
        print(f"  Recall:         {rec:.3f}")
        print(f"  F1-Score:       {f1:.3f}")
        if auc_roc:
            print(f"  AUC-ROC:        {auc_roc:.3f}")
        print(f"  Training time:  {train_time:.2f}s")

        # Save model
        os.makedirs(MODEL_DIR, exist_ok=True)
        model_filename = name.lower().replace(" ", "_") + ".pkl"
        joblib.dump(model, os.path.join(MODEL_DIR, model_filename))

    return results


def plot_confusion_matrices(results, label_encoder):
    """
    Plot 5: Side-by-side confusion matrices for all models.
    """
    class_names = label_encoder.classes_
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(4*n_models, 4))

    for i, (name, res) in enumerate(results.items()):
        cm = res["confusion_matrix"]
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names,
                    ax=axes[i], cbar=False, linewidths=0.5,
                    vmin=0, vmax=1)
        axes[i].set_title(name.replace(" ", "\n"), fontsize=10, fontweight="bold")
        axes[i].set_ylabel("True" if i == 0 else "")
        axes[i].set_xlabel("Predicted")

    fig.suptitle("Normalised Confusion Matrices", fontweight="bold", fontsize=14, y=1.05)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/confusion_matrices.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: confusion_matrices.png")


def plot_roc_curves(results, y_test, label_encoder):
    """
    Plot 6: Multi-class ROC curves for all models.
    """
    class_names = label_encoder.classes_
    n_classes = len(class_names)
    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

    fig, axes = plt.subplots(1, n_classes, figsize=(6*n_classes, 5))
    colors = plt.cm.Set1(np.linspace(0, 0.8, len(results)))

    for cls_idx in range(n_classes):
        for (name, res), color in zip(results.items(), colors):
            if res["y_proba"] is not None:
                fpr, tpr, _ = roc_curve(y_test_bin[:, cls_idx],
                                         res["y_proba"][:, cls_idx])
                roc_auc_val = auc(fpr, tpr)
                axes[cls_idx].plot(fpr, tpr, color=color, linewidth=2,
                                   label=f"{name} (AUC={roc_auc_val:.3f})")

        axes[cls_idx].plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1)
        axes[cls_idx].set_title(f"Class: {class_names[cls_idx]}",
                                 fontweight="bold", fontsize=12)
        axes[cls_idx].set_xlabel("False Positive Rate")
        axes[cls_idx].set_ylabel("True Positive Rate" if cls_idx == 0 else "")
        axes[cls_idx].legend(loc="lower right", fontsize=8)
        axes[cls_idx].set_xlim([-0.02, 1.02])
        axes[cls_idx].set_ylim([-0.02, 1.05])

    fig.suptitle("ROC Curves — One-vs-Rest Classification",
                 fontweight="bold", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/roc_curves.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: roc_curves.png")


def plot_model_comparison(results):
    """
    Plot 7: Bar chart comparing all models across metrics.
    """
    metrics = ["accuracy", "precision", "recall", "f1_score", "auc_roc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]

    # Sort models by accuracy
    sorted_models = sorted(results.keys(),
                           key=lambda x: results[x]["accuracy"], reverse=True)

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(sorted_models))
    width = 0.15
    colors = ["#2ecc71", "#3498db", "#9b59b6", "#f39c12", "#e74c3c"]

    for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        values = [results[m][metric] for m in sorted_models]
        bars = ax.bar(x + i*width, values, width, label=label, color=color,
                      edgecolor="white", linewidth=0.8)
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                    f"{height:.3f}", ha="center", va="bottom", fontsize=7,
                    fontweight="bold")

    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison", fontweight="bold", fontsize=14)
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels([m.replace(" ", "\n") for m in sorted_models], fontsize=9)
    ax.legend(loc="lower right", ncol=5, fontsize=9)
    ax.set_ylim(0.7, 1.05)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/model_comparison.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: model_comparison.png")


def plot_feature_importance(results, feature_names, top_n=15):
    """
    Plot 8: Feature importance from the best tree-based model.
    """
    # Use Random Forest feature importances
    rf_model = results["Random Forest"]["model"]
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))

    ax.barh(range(top_n), importances[indices], color=colors,
            edgecolor="white", linewidth=0.8)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices], fontsize=10)
    ax.set_xlabel("Feature Importance (MDI)", fontsize=12)
    ax.set_title("Top-15 Predictive Features (Random Forest)",
                 fontweight="bold", fontsize=14)

    # Add percentage labels
    for i, idx in enumerate(indices):
        ax.text(importances[idx] + 0.002, i,
                f"{importances[idx]*100:.1f}%",
                va="center", fontsize=9, fontweight="bold")

    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/feature_importance.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: feature_importance.png")


def print_final_summary(results):
    """Print a formatted summary table of all model results."""
    print("\n" + "="*70)
    print("FINAL MODEL COMPARISON SUMMARY")
    print("="*70)

    header = f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'AUC-ROC':>10}"
    print(header)
    print("─" * len(header))

    sorted_models = sorted(results.keys(),
                           key=lambda x: results[x]["accuracy"], reverse=True)

    for name in sorted_models:
        r = results[name]
        auc_str = f"{r['auc_roc']:.3f}" if r["auc_roc"] else "N/A"
        marker = " ★" if name == sorted_models[0] else ""
        print(f"{name:<25} {r['accuracy']:>10.3f} {r['precision']:>10.3f} "
              f"{r['recall']:>8.3f} {r['f1_score']:>8.3f} {auc_str:>10}{marker}")

    best = sorted_models[0]
    print(f"\n🏆 Best Model: {best} (Accuracy: {results[best]['accuracy']:.1%})")


def run_training_pipeline():
    """Execute the complete model training and evaluation pipeline."""
    os.makedirs(FIG_DIR, exist_ok=True)

    # Preprocessing
    print("\n📦 Loading and preprocessing data...")
    df = load_data()
    df = clean_data(df)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, feature_names, le = encode_and_scale(df)

    # Training
    results = train_and_evaluate(X_train, X_test, y_train, y_test, feature_names, le)

    # Visualisations
    print("\n📊 Generating evaluation plots...")
    plot_confusion_matrices(results, le)
    plot_roc_curves(results, y_test, le)
    plot_model_comparison(results)
    plot_feature_importance(results, feature_names)

    # Summary
    print_final_summary(results)

    # Detailed classification report for best model
    best_name = max(results, key=lambda x: results[x]["accuracy"])
    print(f"\n📋 Detailed Classification Report — {best_name}:")
    print(classification_report(y_test, results[best_name]["y_pred"],
                                target_names=le.classes_))

    print(f"\n✅ All models saved to: {MODEL_DIR}/")
    print(f"✅ All figures saved to: {FIG_DIR}/")

    return results


if __name__ == "__main__":
    run_training_pipeline()
