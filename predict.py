"""
Predict fraud on a NEW (unseen) dataset
=======================================
Run:   python predict.py
It asks you to choose a CSV file, then predicts which transactions are fraud.

You can also give the file directly:
       python predict.py my_new_data.csv
       python predict.py my_new_data.csv --threshold 0.3

The CSV must have the columns: Time, V1 ... V28, Amount
(a 'Class' column is optional. If present, the results are also evaluated.)
Run fraud_detection.py once first so the trained model exists.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report

import fraud_utils as fu

OUT_DIR = "outputs"


def ask_for_file():
    """Open a file-selection window; if that is not possible, ask for the path in the terminal."""
    print("\nPlease choose the dataset (CSV file) you want to check for fraud...")
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(title="Select the dataset (CSV)", filetypes=[("CSV files", "*.csv")])
        root.destroy()
        if path:
            return path
    except Exception:
        pass  # no window available -> use the terminal instead
    return input("Enter the path of the CSV file (e.g. sample_unseen_data/unseen_labeled.csv): ").strip().strip('"')


def main():
    parser = argparse.ArgumentParser(description="Predict credit card fraud on a new dataset")
    parser.add_argument("csv", nargs="?", help="path to the new dataset (optional, you will be asked if missing)")
    parser.add_argument("--threshold", type=float, default=0.5, help="fraud probability threshold (default 0.5)")
    args = parser.parse_args()

    print("=" * 60)
    print("  CREDIT CARD FRAUD DETECTION - PREDICT ON NEW DATA")
    print("=" * 60)

    if not os.path.exists(fu.MODEL_PATH):
        sys.exit("\n[ERROR] Trained model not found. Run 'python fraud_detection.py' first.")

    path = args.csv or ask_for_file()
    if not path or not os.path.exists(path):
        sys.exit(f"\n[ERROR] File not found: '{path}'")

    print(f"\n[INFO] Loading: {path}")
    try:
        raw = fu.read_csv_safely(path)
        bundle = fu.load_bundle()
        X, y, info = fu.prepare(raw, bundle)
    except ValueError as e:
        sys.exit(f"\n[ERROR] {e}")
    except Exception as e:
        sys.exit(f"\n[ERROR] Could not read the file as a CSV dataset: {e}")

    print(f"[INFO] Rows read: {info['rows']}")
    if info["rows_with_problems_fixed"]:
        print(f"[WARN] {info['rows_with_problems_fixed']} row(s) had missing/invalid values (filled automatically).")

    prob, pred = fu.predict(bundle, X, args.threshold)
    result = fu.build_output(raw, prob, pred)

    n_fraud = int(pred.sum())
    print("\n" + "-" * 60)
    print(f"  Transactions checked : {len(result)}")
    print(f"  Flagged as FRAUD     : {n_fraud}  ({100 * n_fraud / len(result):.2f}%)")
    print(f"  Legitimate           : {len(result) - n_fraud}")
    print(f"  Threshold used       : {args.threshold}")
    print("-" * 60)

    if n_fraud:
        show = result[result["Prediction"] == "FRAUD"].sort_values("Fraud_Probability", ascending=False).head(10)
        cols = [c for c in ["Time", "Amount", "Fraud_Probability", "Prediction"] if c in show.columns]
        print("\nTop suspicious transactions:")
        print(show[cols].to_string())

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "predictions.csv")
    result.to_csv(out_path, index=False)
    print(f"\n[INFO] All predictions saved to: {out_path}")

    # If the new dataset also has the true answers, show how good the model was on it
    if y is not None:
        print("\n=== EVALUATION ON THIS UNSEEN DATASET (true labels found) ===")
        print(classification_report(y, pred, target_names=["Normal", "Fraud"], digits=4, zero_division=0))
        m = fu.evaluate(y, pred, prob)
        print(f"Confusion matrix:  TN={m['TN']}  FP={m['FP']}  FN={m['FN']}  TP={m['TP']}")
        if "ROC-AUC" in m:
            print(f"ROC-AUC = {m['ROC-AUC']:.4f}   PR-AUC = {m['PR-AUC']:.4f}")
        plt.figure(figsize=(5, 4))
        sns.heatmap([[m["TN"], m["FP"]], [m["FN"], m["TP"]]], annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"])
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Confusion matrix - unseen data")
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/unseen_confusion_matrix.png", dpi=120)
        plt.close()
        print(f"[INFO] Confusion matrix saved to: {OUT_DIR}/unseen_confusion_matrix.png")
    else:
        print("\n(No 'Class' column in this dataset, so only predictions are shown.)")


if __name__ == "__main__":
    main()
