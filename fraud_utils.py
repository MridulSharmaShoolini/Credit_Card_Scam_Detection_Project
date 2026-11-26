"""
Helper functions shared by predict.py (command line) and app.py (web GUI).
They load the saved model, check a new dataset, predict, and evaluate if labels exist.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

MODEL_PATH = "outputs/best_model.joblib"


def load_bundle(path=MODEL_PATH):
    """Load the trained model, scaler and column order saved by fraud_detection.py."""
    return joblib.load(path)


def read_csv_safely(path_or_file):
    """Read a CSV and clean the column names (removes spaces / quotes)."""
    df = pd.read_csv(path_or_file)
    df.columns = [str(c).strip().strip('"').strip("'") for c in df.columns]
    return df


def prepare(df, bundle):
    """Check that the new dataset has the needed columns and clean it.

    Returns (features_df, labels_or_None, info_dict).
    Raises ValueError with a clear message if the dataset cannot be used.
    """
    needed = list(bundle["columns"])
    # allow different upper/lower case in column names (e.g. "amount", "v1")
    lower_map = {c.lower(): c for c in df.columns}
    rename = {lower_map[n.lower()]: n for n in needed + ["Class"] if n.lower() in lower_map}
    df = df.rename(columns=rename)

    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(
            f"The dataset is missing {len(missing)} required column(s): "
            f"{', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}.\n"
            "This model needs the same format as the training data: Time, V1 ... V28, Amount "
            "(a 'Class' column is optional)."
        )

    X = df[needed].apply(pd.to_numeric, errors="coerce")
    n_bad = int(X.isna().any(axis=1).sum())
    if n_bad:
        # fill missing / non-numeric values: column median (0 if the whole column is empty)
        X = X.fillna(X.median()).fillna(0)

    y = None
    if "Class" in df.columns:
        y_try = pd.to_numeric(df["Class"], errors="coerce")
        if y_try.notna().all() and set(y_try.unique()) <= {0, 1}:
            y = y_try.astype(int)

    info = {"rows": len(df), "rows_with_problems_fixed": n_bad, "has_labels": y is not None}
    return X, y, info


def predict(bundle, X, threshold=0.5):
    """Scale Amount/Time like in training, then return (fraud_probability, 0/1 prediction)."""
    X = X.copy()
    X[["Amount", "Time"]] = bundle["scaler"].transform(X[["Amount", "Time"]])
    X = X[bundle["columns"]]
    prob = bundle["model"].predict_proba(X)[:, 1]
    return prob, (prob >= threshold).astype(int)


def evaluate(y_true, pred, prob):
    """Metrics for data that has the true Class column."""
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out = {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1-score": f1_score(y_true, pred, zero_division=0),
        "Accuracy": float((pred == y_true).mean()),
    }
    if y_true.nunique() == 2:  # AUC needs both classes present
        out["ROC-AUC"] = roc_auc_score(y_true, prob)
        out["PR-AUC"] = average_precision_score(y_true, prob)
    return out


def build_output(original_df, prob, pred):
    """Original data + prediction columns, ready to save."""
    out = original_df.copy()
    out["Fraud_Probability"] = np.round(prob, 4)
    out["Prediction"] = np.where(pred == 1, "FRAUD", "Legit")
    return out
