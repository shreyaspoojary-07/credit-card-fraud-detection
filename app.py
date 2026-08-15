import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

MODEL_PATH = "model/model.pkl"
SCALER_PATH = "model/scaler.pkl"
FEATURES_PATH = "model/feature_names.pkl"
SCALE_COLS_PATH = "model/scale_cols.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_names = joblib.load(FEATURES_PATH)  # ['Time','V1',...,'V28','Amount']
scale_cols = joblib.load(SCALE_COLS_PATH)   # e.g. ['Time','Amount'], same order used at fit time


def predict_transaction(input_dict):
    """input_dict: {'Time':.., 'V1':.., ..., 'V28':.., 'Amount':..}"""
    row = pd.DataFrame([input_dict], columns=feature_names)
    row_scaled = row.copy()
    row_scaled[scale_cols] = scaler.transform(row_scaled[scale_cols])
    proba = model.predict_proba(row_scaled)[0][1]
    pred = int(proba >= 0.5)
    return pred, float(proba)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        try:
            # Simplified demo form: user enters Time + Amount, V1-V28 randomized
            # around 0 to simulate an unremarkable transaction, OR "simulate fraud"
            time_val = float(request.form.get("time", 50000))
            amount = float(request.form.get("amount", 100))
            simulate_fraud = request.form.get("simulate_fraud") == "on"

            rng = np.random.default_rng()
            if simulate_fraud:
                v_values = {f"V{i}": rng.uniform(-4, 4) for i in range(1, 29)}
            else:
                v_values = {f"V{i}": rng.normal(0, 1) for i in range(1, 29)}

            input_dict = {"Time": time_val, "Amount": amount, **v_values}
            pred, proba = predict_transaction(input_dict)
            result = {
                "prediction": "FRAUD" if pred == 1 else "LEGITIMATE",
                "probability": round(proba * 100, 2),
                "is_fraud": pred == 1,
            }
        except Exception as e:
            result = {"error": str(e)}

    return render_template("index.html", result=result)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    JSON API — send a full feature row:
    {"Time": 50000, "Amount": 250.5, "V1": -1.2, ..., "V28": 0.3}
    """
    try:
        data = request.get_json(force=True)
        missing = [f for f in feature_names if f not in data]
        if missing:
            return jsonify({"error": f"Missing fields: {missing}"}), 400
        pred, proba = predict_transaction(data)
        return jsonify({
            "prediction": "fraud" if pred == 1 else "legitimate",
            "fraud_probability": round(proba, 4),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
