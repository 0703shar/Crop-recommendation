"""
app.py
------
Flask web application for the Crop Recommendation & Profitability Engine.

Run:
    python app.py

Then open http://127.0.0.1:5000 in your browser.

Make sure you have run `python train_model.py` at least once before
starting the app, so the artifacts/ folder is populated.
"""

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

from model_core import (
    ARTIFACT_DIR, FEATURES, FEATURE_META, CROPS, FUTURE_DAYS_TO_HARVEST,
    estimate_input_cost, predict_yield_for_crop, forecast_price_at_harvest,
)

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load trained artifacts once at startup
# ---------------------------------------------------------------------------

REQUIRED_ARTIFACTS = [
    "crop_pipeline.joblib", "label_encoder.joblib", "crop_yield_models.joblib",
    "price_models.joblib", "price_histories.joblib", "feature_importance.joblib",
]
missing = [f for f in REQUIRED_ARTIFACTS if not os.path.exists(os.path.join(ARTIFACT_DIR, f))]
if missing:
    raise SystemExit(
        "Missing model artifacts: " + ", ".join(missing) +
        "\n\nRun `python train_model.py` first to train and save the models."
    )

pipeline = joblib.load(os.path.join(ARTIFACT_DIR, "crop_pipeline.joblib"))
label_encoder = joblib.load(os.path.join(ARTIFACT_DIR, "label_encoder.joblib"))
crop_yield_models = joblib.load(os.path.join(ARTIFACT_DIR, "crop_yield_models.joblib"))
price_models = joblib.load(os.path.join(ARTIFACT_DIR, "price_models.joblib"))
price_histories = joblib.load(os.path.join(ARTIFACT_DIR, "price_histories.joblib"))
feature_importance = joblib.load(os.path.join(ARTIFACT_DIR, "feature_importance.joblib"))
metrics = joblib.load(os.path.join(ARTIFACT_DIR, "metrics.joblib")) if \
    os.path.exists(os.path.join(ARTIFACT_DIR, "metrics.joblib")) else {}

RNG = np.random.RandomState(7)


# ---------------------------------------------------------------------------
# Core recommendation logic (ports get_profitability_recommendation)
# ---------------------------------------------------------------------------

def get_profitability_recommendation(input_features, top_k=3,
                                      days_to_harvest=FUTURE_DAYS_TO_HARVEST):
    if len(input_features) != len(FEATURES):
        raise ValueError(f"Input must have {len(FEATURES)} features in order {FEATURES}")

    input_df = pd.DataFrame([input_features], columns=FEATURES)
    proba = pipeline.predict_proba(input_df)[0]
    top_ids = np.argsort(proba)[::-1][:top_k]

    results = []
    for cid in top_ids:
        crop = label_encoder.inverse_transform([cid])[0]
        suitability = float(proba[cid])
        yhat = predict_yield_for_crop(crop, input_features, crop_yield_models, RNG)
        price_forecast = forecast_price_at_harvest(crop, price_models, price_histories, days_to_harvest)
        cost = estimate_input_cost(input_features, crop)
        expected_revenue = yhat * price_forecast
        z_profit = round(expected_revenue - cost, 2)

        results.append({
            "crop": crop,
            "suitability_prob": round(suitability, 4),
            "predicted_yield_t_ha": yhat,
            "price_forecast": round(price_forecast, 2),
            "estimated_cost": cost,
            "expected_revenue": round(expected_revenue, 2),
            "z_profit": z_profit,
            "explanation_method": "random_forest_feature_importance",
            "explanation_top_features": [
                {"feature": f, "importance": round(v, 4)} for f, v in feature_importance[:3]
            ],
        })

    results_sorted = sorted(results, key=lambda x: x["z_profit"], reverse=True)
    return results_sorted


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template(
        "index.html",
        features=[{"name": f, **FEATURE_META[f]} for f in FEATURES],
        n_crops=len(CROPS),
        accuracy=round(metrics.get("accuracy", 0) * 100, 2),
    )


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    data = request.get_json(force=True, silent=True) or {}

    try:
        input_features = [float(data[f]) for f in FEATURES]
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": f"Please provide numeric values for all of: {', '.join(FEATURES)}"}), 400

    top_k = int(data.get("top_k", 3))
    top_k = max(1, min(top_k, len(CROPS)))

    try:
        recs = get_profitability_recommendation(input_features, top_k=top_k)
    except Exception as exc:  # pragma: no cover
        return jsonify({"error": str(exc)}), 500

    return jsonify({
        "input": dict(zip(FEATURES, input_features)),
        "recommendations": recs,
    })


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "n_crops": len(CROPS), "accuracy": metrics.get("accuracy")})


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
