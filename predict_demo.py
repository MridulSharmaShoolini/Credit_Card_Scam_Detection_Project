"""Load the saved model and classify a few transactions (run fraud_detection.py first)."""
import joblib
import pandas as pd

bundle = joblib.load("outputs/best_model.joblib")
model, scaler, columns = bundle["model"], bundle["scaler"], bundle["columns"]

# Take 5 normal + 5 fraud sample transactions (replace with your own data / CSV rows)
data = pd.read_csv("creditcard.csv")
sample = pd.concat([data[data.Class == 0].sample(5, random_state=7),
                    data[data.Class == 1].sample(5, random_state=7)])
actual = sample.pop("Class")
sample[["Amount", "Time"]] = scaler.transform(sample[["Amount", "Time"]])
sample = sample[columns]

prob = model.predict_proba(sample)[:, 1]
pred = model.predict(sample)
out = pd.DataFrame({"Actual": actual.values, "Predicted": pred,
                    "Fraud probability": prob.round(3)})
out["Verdict"] = out["Predicted"].map({0: "Legit", 1: "FRAUD ALERT"})
print(out.to_string(index=False))
