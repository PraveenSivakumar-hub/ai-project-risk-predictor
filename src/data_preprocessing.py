"""
Data Preprocessing Module
=========================
Handles data cleaning, feature engineering, encoding, and scaling
for the project risk prediction pipeline.

Author: Praveena Sivakumar
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import joblib
import os


def load_data(filepath="data/project_dataset.csv"):
    """Load the project dataset from CSV."""
    df = pd.read_csv(filepath)
    print(f"Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def clean_data(df):
    """
    Clean the dataset by handling missing values and data types.

    Strategy:
    - Numerical columns: impute with median (robust to outliers)
    - Categorical columns: impute with mode (most frequent value)
    """
    df = df.copy()

    # Separate column types
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c not in ["project_id", "project_outcome"]]

    # Impute numerical missing values with median
    if num_cols:
        num_imputer = SimpleImputer(strategy="median")
        df[num_cols] = num_imputer.fit_transform(df[num_cols])

    # Impute categorical missing values with mode
    if cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

    missing_after = df.isnull().sum().sum()
    print(f"Missing values after cleaning: {missing_after}")

    return df


def engineer_features(df):
    """
    Create derived features to improve model performance.

    New features:
    - budget_risk_flag: binary flag for high budget utilisation (>90%)
    - scope_risk_flag: binary flag for excessive scope changes (>5)
    - team_efficiency: ratio of on-schedule completion to team size
    - engagement_per_stakeholder: engagement score normalised by stakeholder count
    """
    df = df.copy()

    # Budget risk flag: projects using >90% budget are at higher risk
    df["budget_risk_flag"] = (df["budget_utilisation_pct"] > 90).astype(int)

    # Scope creep risk flag: >5 changes per quarter indicates scope creep
    df["scope_risk_flag"] = (df["scope_changes_per_quarter"] > 5).astype(int)

    # Team efficiency: how much on-schedule work per team member
    df["team_efficiency"] = (
        df["on_schedule_completion_pct"] / df["team_size"]
    ).round(2)

    # Engagement per stakeholder
    df["engagement_per_stakeholder"] = (
        df["stakeholder_engagement_score"] / df["num_stakeholders"]
    ).round(3)

    print(f"Engineered 4 new features. Total features: {df.shape[1]}")
    return df


def encode_and_scale(df, test_size=0.2, random_state=42):
    """
    Encode categorical variables, scale numerical features,
    and split into train/test sets.

    Returns
    -------
    X_train, X_test, y_train, y_test : arrays
        Preprocessed train and test splits.
    feature_names : list
        Names of all features after encoding.
    label_encoder : LabelEncoder
        Fitted encoder for target variable.
    """
    df = df.copy()

    # Encode target variable
    le = LabelEncoder()
    y = le.fit_transform(df["project_outcome"])
    print(f"Target classes: {list(le.classes_)}")

    # Drop non-feature columns
    drop_cols = ["project_id", "project_outcome"]
    X = df.drop(columns=drop_cols)

    # Identify column types
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    # One-hot encode categorical features
    X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=False)
    feature_names = X_encoded.columns.tolist()

    # Train-test split (stratified to maintain class proportions)
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    # Scale numerical features only (preserve one-hot binary columns)
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set:  {X_test.shape[0]} samples")
    print(f"Features:  {X_train.shape[1]}")

    # Save scaler and encoder for later use
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(le, "models/label_encoder.pkl")

    return (X_train.values, X_test.values,
            y_train, y_test,
            feature_names, le)


if __name__ == "__main__":
    # Quick test of the preprocessing pipeline
    df = load_data()
    df = clean_data(df)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, features, le = encode_and_scale(df)
    print(f"\nPreprocessing complete!")
    print(f"Feature count: {len(features)}")
    print(f"Sample features: {features[:10]}")
