"""
train_model.py
---------------
Run this once (or any time you want to retrain) to build the synthetic
dataset and train every model the app needs:

    python train_model.py

It saves everything into ./artifacts/ as joblib files:
    - crop_pipeline.joblib      (StandardScaler + RandomForestClassifier)
    - label_encoder.joblib      (crop name <-> id mapping)
    - crop_yield_models.joblib  (per-crop LinearRegression yield models)
    - price_models.joblib       (per-crop LinearRegression price-trend models)
    - price_histories.joblib    (synthetic historical price series)
    - feature_importance.joblib (global RandomForest feature importances)
    - metrics.joblib            (test accuracy, for display in the UI)
"""

import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score

from model_core import (
    ARTIFACT_DIR, FEATURES, CROPS,
    generate_simulated_data, synthetic_yield, simulate_price_series,
)

RANDOM_STATE = 42


def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    print("Generating synthetic training data...")
    df = generate_simulated_data(num_samples=2200, random_state=RANDOM_STATE)
    print(f"  -> {len(df)} rows, {df['crop_label'].nunique()} crop classes")

    # --- 1. Crop suitability classifier -----------------------------------
    le = LabelEncoder()
    df["crop_id"] = le.fit_transform(df["crop_label"])
    X = df[FEATURES].copy()
    y = df["crop_id"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE)),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Random Forest test accuracy: {acc * 100:.2f}%")

    # Global feature importance straight from the trained forest -- fast,
    # and used to power the "what mattered most" explanation in the UI.
    importances = pipeline.named_steps["rf"].feature_importances_
    feature_importance = sorted(
        zip(FEATURES, importances.tolist()), key=lambda x: x[1], reverse=True
    )

    # --- 2. Per-crop yield regressors --------------------------------------
    print("Training per-crop yield regressors...")
    df["yield_t_ha"] = synthetic_yield(df, random_state=RANDOM_STATE)
    crop_yield_models = {}
    for crop in CROPS:
        sub = df[df["crop_label"] == crop]
        if len(sub) < 20:
            continue
        lr = LinearRegression()
        lr.fit(sub[FEATURES], sub["yield_t_ha"])
        crop_yield_models[crop] = lr
    print(f"  -> yield models trained for {len(crop_yield_models)} crops")

    # --- 3. Per-crop price trend models ------------------------------------
    print("Simulating price history and training price-trend models...")
    price_histories = simulate_price_series(seed=RANDOM_STATE)
    price_models = {}
    for crop, series in price_histories.items():
        X_idx = np.arange(len(series)).reshape(-1, 1)
        lr = LinearRegression()
        lr.fit(X_idx, series.values)
        price_models[crop] = lr
    print(f"  -> price models trained for {len(price_models)} crops")

    # --- 4. Save everything --------------------------------------------------
    joblib.dump(pipeline, os.path.join(ARTIFACT_DIR, "crop_pipeline.joblib"))
    joblib.dump(le, os.path.join(ARTIFACT_DIR, "label_encoder.joblib"))
    joblib.dump(crop_yield_models, os.path.join(ARTIFACT_DIR, "crop_yield_models.joblib"))
    joblib.dump(price_models, os.path.join(ARTIFACT_DIR, "price_models.joblib"))
    joblib.dump(price_histories, os.path.join(ARTIFACT_DIR, "price_histories.joblib"))
    joblib.dump(feature_importance, os.path.join(ARTIFACT_DIR, "feature_importance.joblib"))
    joblib.dump({"accuracy": acc, "n_samples": len(df)}, os.path.join(ARTIFACT_DIR, "metrics.joblib"))

    print(f"\nAll artifacts saved to: {ARTIFACT_DIR}")
    print("You can now run the app with:  python app.py")


if __name__ == "__main__":
    main()
