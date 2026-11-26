# Credit Card Fraud Detection (Machine Learning)

By Mridul Sharma (GF202458859) and Nelson Debarma (GF202453687) - B.Tech CSE, 5th Semester

Classical ML only (no deep learning): Logistic Regression, Decision Tree, Random Forest.

## Setup
    pip install -r requirements.txt

## Get the dataset (required)
The dataset is not stored in this repository because it is larger than GitHub's 100 MB file limit.
1. Download `creditcard.csv` from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Place it in the same folder as `fraud_detection.py`

## Run
    python fraud_detection.py     # trains on creditcard.csv (download it first, see above)
    python predict_demo.py        # use the saved model on sample transactions
    python predict.py             # asks for a NEW dataset (CSV) and predicts fraud on it
    streamlit run app.py          # web GUI (opens in your browser)

Dataset: Credit Card Fraud Detection (ULB Machine Learning Group + Worldline), 284,807 transactions
from European cardholders (Sept 2013), 492 frauds (0.172%). Features V1-V28 are PCA-transformed for
confidentiality; Time, Amount and Class (1 = fraud) are original.
Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Predict on new (unseen) data
Run `python predict.py`. A file window opens (or you type the path). Choose any CSV with the columns
`Time, V1 ... V28, Amount` (optional `Class`). The program prints how many transactions are fraud, lists the most
suspicious ones, saves everything to `outputs/predictions.csv`, and, if the file has a `Class` column, also prints
precision / recall / confusion matrix for that data. You can also pass the file directly:
`python predict.py sample_unseen_data/unseen_labeled.csv --threshold 0.5`.

`sample_unseen_data/` holds two ready-made test files taken from the 25% of the dataset the model never trained on
(3,040 transactions, 40 frauds), one with and one without the `Class` column.
The same feature is available in the web GUI under **Predict on New Dataset**.

## Web GUI
After running `fraud_detection.py` once, start the web app with `streamlit run app.py`.
It opens at http://localhost:8501 and has 4 tabs: Overview, Predict on New Dataset (upload a CSV, get predictions),
Check a Transaction (sample or manual input) and Model Results. The sidebar slider changes the fraud-alert threshold.

## Pipeline
1. Load data  2. Explore (class imbalance)  3. Remove duplicates, stratified 75/25 split, scale Amount & Time
4. Train 3 models with class_weight (handles imbalance)  5. Evaluate: Precision, Recall, F1, ROC-AUC, PR-AUC
6. Save plots + best model into `outputs/`

## Why not just accuracy?
Fraud is ~0.2% of transactions, so a model predicting "never fraud" gets 99.8% accuracy and is useless.
We therefore focus on Recall (frauds caught), Precision (false alarms) and PR-AUC.
