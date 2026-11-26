"""
Credit Card Fraud Detection using classical Machine Learning
=============================================================
Course : Machine Learning
Models : Logistic Regression, Decision Tree, Random Forest (no deep learning)

Usage:
    python fraud_detection.py                       # uses creditcard.csv in this folder
    python fraud_detection.py --data other.csv      # use a different CSV

Kaggle dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
(columns: Time, V1..V28, Amount, Class  where Class = 1 means fraud)
"""

import argparse
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
OUT_DIR = "outputs"


# ----------------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------------
def make_synthetic_data(n_samples=60000, fraud_ratio=0.01):
    """Create a demo dataset that looks like the Kaggle credit card data.
    Used only when the real CSV is not available."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=28,
        n_informative=14,
        n_redundant=4,
        n_clusters_per_class=1,
        weights=[1 - fraud_ratio, fraud_ratio],
        class_sep=2.5,
        flip_y=0.0005,
        random_state=RANDOM_STATE,
    )
    rng = np.random.RandomState(RANDOM_STATE)
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = rng.randint(0, 172800, size=n_samples)  # seconds over 2 days
    amount = rng.exponential(scale=80, size=n_samples)
    amount[y == 1] *= rng.uniform(0.5, 3.0, size=(y == 1).sum())  # frauds vary more
    df["Amount"] = amount.round(2)
    df["Class"] = y
    return df


def load_data(path):
    if path and os.path.exists(path):
        print(f"[INFO] Loading real dataset: {path}")
        return pd.read_csv(path)
    if path:
        print(f"[WARN] '{path}' not found. Falling back to synthetic demo data.")
    else:
        print("[INFO] No dataset given. Using synthetic demo data.")
    return make_synthetic_data()


# ----------------------------------------------------------------------------
# 2. EXPLORE + PREPROCESS
# ----------------------------------------------------------------------------
def explore(df):
    print("\n=== DATASET OVERVIEW ===")
    print("Shape            :", df.shape)
    print("Missing values   :", int(df.isnull().sum().sum()))
    counts = df["Class"].value_counts()
    print("Normal (0)       :", counts.get(0, 0))
    print("Fraud  (1)       :", counts.get(1, 0))
    print(f"Fraud percentage : {100 * counts.get(1, 0) / len(df):.3f}%")

    plt.figure(figsize=(5, 4))
    sns.countplot(x="Class", data=df, hue="Class", palette="Set2", legend=False)
    plt.title("Class distribution (0 = Normal, 1 = Fraud)")
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/01_class_distribution.png", dpi=120)
    plt.close()


def preprocess(df):
    df = df.drop_duplicates().dropna().copy()
    X = df.drop("Class", axis=1)
    y = df["Class"]
    # stratify keeps the same fraud ratio in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )
    # Amount and Time are on a different scale than the V features -> standardize.
    # The scaler is fitted on TRAIN data only, so no test information leaks in.
    scaler = StandardScaler()
    cols = ["Amount", "Time"]
    X_train, X_test = X_train.copy(), X_test.copy()
    X_train[cols] = scaler.fit_transform(X_train[cols])
    X_test[cols] = scaler.transform(X_test[cols])
    return X_train, X_test, y_train, y_test, scaler


# ----------------------------------------------------------------------------
# 3. TRAIN + EVALUATE
# ----------------------------------------------------------------------------
def get_models():
    # class_weight="balanced" handles the imbalance: fraud mistakes cost more
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=12, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE,
        ),
    }


def evaluate(models, X_train, X_test, y_train, y_test):
    rows, probas = [], {}
    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        probas[name] = proba

        print(classification_report(y_test, pred, target_names=["Normal", "Fraud"], digits=4))
        rows.append({
            "Model": name,
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1-score": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba),
            "PR-AUC": average_precision_score(y_test, proba),
        })
    results = pd.DataFrame(rows).set_index("Model").round(4)
    return results, probas


# ----------------------------------------------------------------------------
# 4. PLOTS
# ----------------------------------------------------------------------------
def plot_results(results, probas, models, y_test, X_cols, best_name):
    # model comparison
    results.plot(kind="bar", figsize=(9, 5), rot=0, colormap="viridis")
    plt.title("Model comparison")
    plt.ylim(0, 1.05)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/02_model_comparison.png", dpi=120)
    plt.close()

    # ROC curves
    plt.figure(figsize=(6, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/03_roc_curves.png", dpi=120)
    plt.close()

    # Precision-Recall curves (more meaningful for imbalanced data)
    plt.figure(figsize=(6, 5))
    for name, p in probas.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        plt.plot(rec, prec, label=f"{name} (AP={average_precision_score(y_test, p):.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/04_precision_recall_curves.png", dpi=120)
    plt.close()

    # confusion matrix of best model
    pred = (probas[best_name] >= 0.5).astype(int)
    cm = confusion_matrix(y_test, pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/05_confusion_matrix.png", dpi=120)
    plt.close()

    # feature importance (tree based models)
    best_model = models[best_name]
    if hasattr(best_model, "feature_importances_"):
        imp = pd.Series(best_model.feature_importances_, index=X_cols).nlargest(10)
        plt.figure(figsize=(6, 5))
        imp[::-1].plot(kind="barh", color="teal")
        plt.title(f"Top 10 important features - {best_name}")
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/06_feature_importance.png", dpi=120)
        plt.close()


# ----------------------------------------------------------------------------
# 5. MAIN
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Credit Card Fraud Detection")
    parser.add_argument("--data", default="creditcard.csv", help="path to creditcard.csv")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_data(args.data)
    explore(df)
    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")

    models = get_models()
    results, probas = evaluate(models, X_train, X_test, y_train, y_test)

    print("\n=== FINAL COMPARISON ===")
    print(results)
    results.to_csv(f"{OUT_DIR}/results.csv")

    # choose best model by F1 (balance of precision and recall on the fraud class)
    best_name = results["F1-score"].idxmax()
    print(f"\n[RESULT] Best model: {best_name}")

    plot_results(results, probas, models, y_test, X_train.columns, best_name)

    joblib.dump({"model": models[best_name], "scaler": scaler,
                 "columns": list(X_train.columns)}, f"{OUT_DIR}/best_model.joblib")
    print(f"[INFO] Model + plots saved in '{OUT_DIR}/' folder")


if __name__ == "__main__":
    main()
