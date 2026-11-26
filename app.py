"""
Credit Card Fraud Detection - Web GUI (Streamlit)
Run:  streamlit run app.py
(Run fraud_detection.py once first so that outputs/best_model.joblib exists.)
"""

import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import fraud_utils as fu

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

MODEL_PATH = "outputs/best_model.joblib"
DATA_PATH = "creditcard.csv"
OUT = "outputs"

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 3.2rem; max-width: 1200px;}
    .hero {
        background: linear-gradient(120deg, #1F3A5F 0%, #2A9D8F 100%);
        padding: 1.8rem 2rem; border-radius: 16px; color: white; margin-bottom: 1.2rem;
    }
    .hero h1 {margin: 0; padding: 0; font-size: 2.1rem; color: white;}
    .hero p {margin: .4rem 0 0 0; font-size: 1.05rem; opacity: .92; color: white;}
    .card {
        background: white; border: 1px solid #E3E8EE; border-radius: 14px;
        padding: 1.1rem 1.3rem; box-shadow: 0 2px 8px rgba(31,58,95,.06); height: 100%;
    }
    .card .num {font-size: 2rem; font-weight: 700; line-height: 1.2; color: #1F3A5F;}
    .card span {color: #5B6770; font-size: .92rem;}
    .card.red .num {color: #E76F51;}
    .card.green .num {color: #2A9D8F;}
    .verdict {
        border-radius: 16px; padding: 1.4rem 1.6rem; text-align: center; color: white;
        font-size: 1.6rem; font-weight: 700; margin-bottom: .8rem;
    }
    .verdict small {display: block; font-size: .95rem; font-weight: 400; opacity: .95; margin-top: .3rem;}
    .legit {background: linear-gradient(120deg, #2A9D8F, #3DB9A6);}
    .fraud {background: linear-gradient(120deg, #E76F51, #D1495B);}
    .bar-wrap {background: #E9EEF3; border-radius: 10px; height: 18px; overflow: hidden;}
    .bar {height: 18px; border-radius: 10px;}
    .step {background:#F4F7FA; border-left: 5px solid #2A9D8F; border-radius: 8px;
           padding: .7rem 1rem; margin-bottom: .6rem; color:#1B2733;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Loading (cached so it is fast)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def stat_card(value, label, kind=""):
    return f'<div class="card {kind}"><div class="num">{value}</div><span>{label}</span></div>'


def predict(bundle, df_raw, threshold):
    """df_raw: dataframe with Time, V1..V28, Amount (raw, unscaled)."""
    X = df_raw.copy()
    X[["Amount", "Time"]] = bundle["scaler"].transform(X[["Amount", "Time"]])
    X = X[bundle["columns"]]
    prob = bundle["model"].predict_proba(X)[:, 1]
    return prob, (prob >= threshold).astype(int)


def show_verdict(prob, threshold):
    is_fraud = prob >= threshold
    cls = "fraud" if is_fraud else "legit"
    text = "🚨 FRAUD ALERT" if is_fraud else "✅ LEGITIMATE TRANSACTION"
    st.markdown(
        f'<div class="verdict {cls}">{text}<small>Fraud probability: {prob * 100:.1f}%</small></div>',
        unsafe_allow_html=True,
    )
    color = "#D1495B" if is_fraud else "#2A9D8F"
    st.markdown(
        f'<div class="bar-wrap"><div class="bar" style="width:{max(prob * 100, 1):.1f}%;background:{color};"></div></div>'
        f'<div style="display:flex;justify-content:space-between;color:#5B6770;font-size:.85rem;">'
        f'<span>0%</span><span>Threshold {threshold * 100:.0f}%</span><span>100%</span></div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>💳 Credit Card Fraud Detection</h1>
      <p>Machine Learning project &nbsp;|&nbsp; Logistic Regression · Decision Tree · Random Forest</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Please run `python fraud_detection.py` once, then reload this page.")
    st.stop()
if not os.path.exists(DATA_PATH):
    st.error("`creditcard.csv` not found. Download it from Kaggle and place it in this folder.")
    st.stop()

bundle = load_model()
df = load_data()
results = pd.read_csv(f"{OUT}/results.csv", index_col=0)
best_name = results["F1-score"].idxmax()

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider(
        "Fraud alert threshold", 0.05, 0.95, 0.50, 0.05,
        help="A transaction is flagged as fraud when its fraud probability is at least this value. "
             "Lower = catch more frauds but more false alarms. Higher = fewer false alarms but more missed frauds.",
    )
    st.caption(f"Active model: **{best_name}**")
    st.divider()
    st.markdown("**Project by**")
    st.markdown("Mridul Sharma  \nGF202458859")
    st.markdown("Nelson Debarma  \nGF202453687")
    st.caption("B.Tech CSE, 5th Semester  \nGuided by Maya Thapa")

features = list(bundle["columns"])

tab_home, tab_batch, tab_check, tab_results = st.tabs(
    ["🏠 Overview", "📁 Predict on New Dataset", "🔍 Check a Transaction", "📊 Model Results"]
)

# ----------------------------------------------------------------------------
# Tab 1: Overview
# ----------------------------------------------------------------------------
with tab_home:
    n_total = len(df)
    n_fraud = int(df["Class"].sum())
    best = results.loc[best_name]

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(stat_card(f"{n_total:,}", "Transactions in dataset"), unsafe_allow_html=True)
    c2.markdown(stat_card(f"{n_fraud:,}", f"Frauds ({100 * n_fraud / n_total:.3f}%)", "red"), unsafe_allow_html=True)
    c3.markdown(stat_card(f"{best['Precision'] * 100:.1f}%", "Precision of best model", "green"), unsafe_allow_html=True)
    c4.markdown(stat_card(f"{best['Recall'] * 100:.1f}%", "Recall of best model", "green"), unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("How it works")
        for i, t in enumerate([
            "<b>Load data</b>: 284,807 real European card transactions (Kaggle).",
            "<b>Clean & split</b>: remove duplicates, 75% training / 25% testing.",
            "<b>Scale</b>: standardise Amount and Time.",
            "<b>Train</b>: Logistic Regression, Decision Tree and Random Forest with class weights.",
            f"<b>Select</b>: <b>{best_name}</b> gives the best F1-score and is used here for prediction.",
        ], 1):
            st.markdown(f'<div class="step">{i}. {t}</div>', unsafe_allow_html=True)
    with right:
        st.subheader("Class imbalance")
        st.image(f"{OUT}/01_class_distribution.png", width="stretch")
        st.caption("Fraud is extremely rare, so accuracy alone is misleading.")

# ----------------------------------------------------------------------------
# Tab 2: Check a transaction
# ----------------------------------------------------------------------------
with tab_check:
    st.subheader("Check a transaction")
    mode = st.radio("Choose input method", ["🎲 Pick a sample from the dataset", "✍️ Enter values manually"], horizontal=True)

    if mode.startswith("🎲"):
        b1, b2, b3 = st.columns(3)
        if b1.button("Random legitimate transaction", width="stretch"):
            st.session_state["row"] = df[df.Class == 0].sample(1).iloc[0]
        if b2.button("Random fraud transaction", width="stretch"):
            st.session_state["row"] = df[df.Class == 1].sample(1).iloc[0]
        if b3.button("Random any transaction", width="stretch"):
            st.session_state["row"] = df.sample(1).iloc[0]

        row = st.session_state.get("row")
        if row is None:
            st.info("Click one of the buttons above to load a transaction.")
        else:
            prob, _ = predict(bundle, pd.DataFrame([row[features]]), threshold)
            col_a, col_b = st.columns([1.2, 1])
            with col_a:
                show_verdict(prob[0], threshold)
            with col_b:
                actual = "Fraud" if row["Class"] == 1 else "Legitimate"
                ok = (prob[0] >= threshold) == (row["Class"] == 1)
                st.metric("Amount", f"{row['Amount']:,.2f}")
                st.metric("Actual label in dataset", actual)
                st.write("✅ Model is correct" if ok else "❌ Model is wrong on this one")
            with st.expander("See all feature values"):
                st.dataframe(row[features].to_frame("value").T, width="stretch")
            st.caption("Note: samples may include transactions the model saw during training.")
    else:
        st.write("Set the transaction values. The 8 most important features are adjustable; the rest are set to typical values.")
        normal = df[df.Class == 0][features].median()
        fraudm = df[df.Class == 1][features].median()
        top = ["V14", "V10", "V12", "V4", "V17", "V3", "V11", "V16"]

        def load_example(kind):
            src = fraudm if kind == "fraud" else normal
            for f in top:
                st.session_state[f"s_{f}"] = round(float(src[f]), 1)

        for f in top:  # first-time defaults
            st.session_state.setdefault(f"s_{f}", round(float(normal[f]), 1))

        e1, e2, _ = st.columns([1, 1, 2])
        e1.button("Load fraud-like example", on_click=load_example, args=("fraud",), width="stretch")
        e2.button("Load normal example", on_click=load_example, args=("normal",), width="stretch")

        c1, c2 = st.columns(2)
        amount = c1.number_input("Amount", min_value=0.0, value=50.0, step=10.0)
        time_s = c2.number_input("Time (seconds since first transaction)", min_value=0, value=40000, step=1000)

        vals = {}
        for r in range(2):
            cols = st.columns(4)
            for col, f in zip(cols, top[r * 4:(r + 1) * 4]):
                lo = min(float(df[f].quantile(0.001)), float(fraudm[f]) - 1)
                hi = max(float(df[f].quantile(0.999)), float(fraudm[f]) + 1)
                vals[f] = col.slider(f, round(lo, 1), round(hi, 1), step=0.1, key=f"s_{f}")

        row = normal.copy()
        row["Amount"], row["Time"] = amount, time_s
        for f, v in vals.items():
            row[f] = v
        prob, _ = predict(bundle, pd.DataFrame([row[features]]), threshold)
        st.write("")
        show_verdict(prob[0], threshold)

# ----------------------------------------------------------------------------
# Tab 4: Model results
# ----------------------------------------------------------------------------
with tab_results:
    st.subheader("Model comparison (test set)")
    st.dataframe(
        results.style.format("{:.4f}").highlight_max(axis=0, color="#CFEFE9"),
        width="stretch",
    )
    st.caption("Highlighted = best value in each column. Random Forest gives the best balance of precision and recall.")

    a, b = st.columns(2)
    a.image(f"{OUT}/02_model_comparison.png", caption="Model comparison", width="stretch")
    b.image(f"{OUT}/05_confusion_matrix.png", caption=f"Confusion matrix – {best_name}", width="stretch")
    c, d = st.columns(2)
    c.image(f"{OUT}/03_roc_curves.png", caption="ROC curves", width="stretch")
    d.image(f"{OUT}/04_precision_recall_curves.png", caption="Precision-recall curves", width="stretch")
    st.image(f"{OUT}/06_feature_importance.png", caption="Most important features", width=520)

# ----------------------------------------------------------------------------
# Tab: Predict on a NEW (unseen) dataset
# ----------------------------------------------------------------------------
with tab_batch:
    st.subheader("Predict on a new, unseen dataset")
    st.write(
        "Upload any CSV file the model has **never seen**. The app checks every transaction and tells you which ones look like fraud. "
        "If your file also contains the true **Class** column (1 = fraud), the app additionally shows how accurate the model was."
    )
    st.info("Required columns: **Time, V1 … V28, Amount**.  Optional: **Class**.  Other columns (like an ID) are ignored.")

    up = st.file_uploader("Choose your dataset (CSV)", type="csv", key="new_data")

    if up is None:
        st.write("No file yet? Download a ready-made unseen sample, then upload it above:")
        d1, d2 = st.columns(2)
        for col, name, label in [(d1, "unseen_labeled.csv", "⬇️ Sample WITH Class column (shows accuracy)"),
                                 (d2, "unseen_unlabeled.csv", "⬇️ Sample WITHOUT Class column (predictions only)")]:
            p = f"sample_unseen_data/{name}"
            if os.path.exists(p):
                col.download_button(label, open(p, "rb").read(), name, "text/csv", width="stretch")
    else:
        try:
            raw = fu.read_csv_safely(up)
            X_new, y_new, info = fu.prepare(raw, bundle)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        except Exception as e:
            st.error(f"Could not read this file as a CSV dataset: {e}")
            st.stop()

        if info["rows_with_problems_fixed"]:
            st.warning(f"{info['rows_with_problems_fixed']} row(s) had missing or invalid values. They were filled automatically.")

        prob, pred = fu.predict(bundle, X_new, threshold)
        out = fu.build_output(raw, prob, pred)
        n_flag = int(pred.sum())

        m1, m2, m3 = st.columns(3)
        m1.markdown(stat_card(f"{len(out):,}", "Transactions checked"), unsafe_allow_html=True)
        m2.markdown(stat_card(f"{n_flag:,}", f"Flagged as fraud ({100 * n_flag / len(out):.2f}%)", "red"), unsafe_allow_html=True)
        m3.markdown(stat_card(f"{len(out) - n_flag:,}", "Legitimate", "green"), unsafe_allow_html=True)

        if y_new is not None:
            st.write("")
            st.subheader("How well did the model do on this data?")
            met = fu.evaluate(y_new, pred, prob)
            e1, e2, e3, e4 = st.columns(4)
            e1.markdown(stat_card(f"{met['Precision'] * 100:.1f}%", "Precision", "green"), unsafe_allow_html=True)
            e2.markdown(stat_card(f"{met['Recall'] * 100:.1f}%", "Recall (frauds caught)", "green"), unsafe_allow_html=True)
            e3.markdown(stat_card(f"{met['F1-score']:.3f}", "F1-score", "green"), unsafe_allow_html=True)
            e4.markdown(stat_card(f"{met['TP']} / {met['TP'] + met['FN']}", "Frauds caught / total frauds"), unsafe_allow_html=True)
            st.write("")
            cm = pd.DataFrame(
                [[met["TN"], met["FP"]], [met["FN"], met["TP"]]],
                index=["Actual: Legit", "Actual: Fraud"], columns=["Predicted: Legit", "Predicted: Fraud"],
            )
            st.dataframe(cm, width="stretch")
            st.caption(
                "If this file contains transactions that were part of the model's training data, these numbers will look better than real-world performance."
            )

        st.write("")
        st.subheader("Predictions")
        view = st.radio("Show", ["Only flagged frauds", "All transactions"], horizontal=True)
        table = out[out["Prediction"] == "FRAUD"] if view.startswith("Only") else out
        st.dataframe(table.sort_values("Fraud_Probability", ascending=False).head(500), width="stretch")
        if len(table) > 500:
            st.caption("Showing the top 500 rows by fraud probability. Download the full file below.")
        st.download_button("⬇️ Download all predictions (CSV)", out.to_csv(index=False).encode(), "fraud_predictions.csv", "text/csv")
