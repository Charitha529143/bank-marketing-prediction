"""Shared feature engineering for the Bank Marketing project.

Kept in its own module so the saved model (joblib) and the Streamlit app
can both import the exact same code.
"""
import pandas as pd

NUMERIC_COLS = [
    "age", "balance", "day", "campaign", "pdays", "previous",
    "previously_contacted", "total_contacts",
]
CATEGORICAL_COLS = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "poutcome", "age_group",
]

AGE_BINS = [0, 25, 35, 45, 55, 65, 120]
AGE_LABELS = ["<=25", "26-35", "36-45", "46-55", "56-65", "65+"]


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Row-wise feature engineering (no statistics learned from data, so no leakage)."""
    X = X.copy()
    X["age_group"] = pd.cut(X["age"], bins=AGE_BINS, labels=AGE_LABELS).astype(str)
    X["previously_contacted"] = (X["pdays"] != -1).astype(int)
    X["total_contacts"] = X["campaign"] + X["previous"]
    return X
