"""Flask web app for the Sales Prediction project."""
import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)

MODEL_PATH = ROOT / "models" / "best_model.joblib"
META_PATH = ROOT / "reports" / "metrics.json"
if not MODEL_PATH.exists():
    raise SystemExit("Model not found. Run: python src/generate_data.py && python src/train.py")

model = joblib.load(MODEL_PATH)
meta = json.loads(META_PATH.read_text())


@app.route("/")
def index():
    return render_template("index.html", meta=meta, best=meta["metrics"][meta["best_model"]])


@app.route("/reports/<path:name>")
def reports(name):
    return send_from_directory(ROOT / "reports", name)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        d = request.get_json(force=True)
        month = int(d["month"])
        row = pd.DataFrame([{
            "store_id": int(d["store_id"]),
            "price": float(d["price"]),
            "discount_pct": float(d["discount_pct"]),
            "promotion": int(d["promotion"]),
            "marketing_spend": float(d["marketing_spend"]),
            "holiday": int(d["holiday"]),
            "temperature_c": float(d["temperature_c"]),
            "month": month,
            "day_of_week": int(d["day_of_week"]),
            "product_category": d["product_category"],
        }])
        if not 1 <= month <= 12:
            raise ValueError("month must be 1-12")
        return jsonify(prediction=round(float(model.predict(row)[0]), 2))
    except (KeyError, ValueError, TypeError) as e:
        return jsonify(error=f"Invalid input: {e}"), 400


if __name__ == "__main__":
    app.run(debug=False, port=5000)
