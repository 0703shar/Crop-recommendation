"""
model_core.py
--------------
Shared constants + functions for the Crop Recommendation & Profitability
Engine. Used by both train_model.py (offline training) and app.py (the
Flask web app that serves predictions).
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

FEATURE_META = {
    "N":           {"label": "Nitrogen (N)",     "unit": "kg/ha", "min": 0,   "max": 140, "step": 1,   "default": 60},
    "P":           {"label": "Phosphorus (P)",   "unit": "kg/ha", "min": 5,   "max": 145, "step": 1,   "default": 45},
    "K":           {"label": "Potassium (K)",    "unit": "kg/ha", "min": 5,   "max": 205, "step": 1,   "default": 45},
    "temperature": {"label": "Temperature",      "unit": "°C",    "min": 8,   "max": 45,  "step": 0.1, "default": 25},
    "humidity":    {"label": "Humidity",         "unit": "%",     "min": 10,  "max": 100, "step": 0.1, "default": 65},
    "ph":          {"label": "Soil pH",           "unit": "",      "min": 3.5, "max": 9.5, "step": 0.1, "default": 6.5},
    "rainfall":    {"label": "Rainfall",          "unit": "mm",    "min": 20,  "max": 300, "step": 1,   "default": 150},
}

CROPS = [
    "rice", "maize", "chickpea", "kidneybeans", "pigeonpeas",
    "mothbeans", "mungbean", "blackgram", "lentil", "pomegranate",
    "banana", "mango", "grapes", "watermelon", "muskmelon", "apple",
    "orange", "papaya", "coconut", "cotton", "jute", "coffee",
]

DAYS_HISTORY = 180
FUTURE_DAYS_TO_HARVEST = 90

DEFAULT_FIXED_COST = 200
FERT_COST_PER_UNIT_N = 0.5
FERT_COST_PER_UNIT_P = 0.6
FERT_COST_PER_UNIT_K = 0.4
LABOR_COST = 150

CROP_PROFILES = {
    "rice":        {"N": (60, 100), "P": (35, 60),  "K": (35, 45),  "temperature": (20, 27), "humidity": (78, 90), "ph": (5.5, 7.0), "rainfall": (150, 300)},
    "maize":       {"N": (60, 100), "P": (35, 60),  "K": (15, 25),  "temperature": (18, 27), "humidity": (55, 75), "ph": (5.5, 7.0), "rainfall": (60, 110)},
    "chickpea":    {"N": (20, 60),  "P": (60, 80),  "K": (75, 85),  "temperature": (15, 25), "humidity": (14, 25), "ph": (5.5, 7.5), "rainfall": (65, 100)},
    "kidneybeans": {"N": (20, 40),  "P": (60, 80),  "K": (15, 25),  "temperature": (15, 25), "humidity": (18, 25), "ph": (5.5, 6.5), "rainfall": (60, 150)},
    "pigeonpeas":  {"N": (20, 40),  "P": (60, 80),  "K": (15, 25),  "temperature": (18, 37), "humidity": (30, 70), "ph": (4.5, 7.0), "rainfall": (120, 220)},
    "mothbeans":   {"N": (0, 40),   "P": (35, 60),  "K": (15, 25),  "temperature": (24, 32), "humidity": (30, 60), "ph": (4.0, 9.5),  "rainfall": (35, 70)},
    "mungbean":    {"N": (0, 40),   "P": (35, 60),  "K": (15, 25),  "temperature": (25, 35), "humidity": (70, 90), "ph": (6.0, 7.5), "rainfall": (40, 65)},
    "blackgram":   {"N": (20, 40),  "P": (55, 75),  "K": (15, 25),  "temperature": (25, 35), "humidity": (60, 75), "ph": (6.0, 7.5), "rainfall": (60, 80)},
    "lentil":      {"N": (0, 30),   "P": (55, 75),  "K": (15, 25),  "temperature": (15, 30), "humidity": (60, 70), "ph": (6.0, 7.0), "rainfall": (40, 60)},
    "pomegranate": {"N": (0, 20),   "P": (5, 20),   "K": (25, 45),  "temperature": (18, 25), "humidity": (85, 95), "ph": (6.0, 7.0), "rainfall": (35, 55)},
    "banana":      {"N": (80, 120), "P": (70, 95),  "K": (45, 55),  "temperature": (23, 30), "humidity": (75, 85), "ph": (5.5, 6.5), "rainfall": (90, 120)},
    "mango":       {"N": (0, 20),   "P": (15, 40),  "K": (25, 45),  "temperature": (27, 35), "humidity": (40, 55), "ph": (4.5, 7.0), "rainfall": (70, 100)},
    "grapes":      {"N": (0, 20),   "P": (110, 145),"K": (180, 205),"temperature": (15, 32), "humidity": (75, 85), "ph": (5.5, 7.0), "rainfall": (60, 75)},
    "watermelon":  {"N": (80, 120), "P": (5, 20),   "K": (45, 55),  "temperature": (24, 27), "humidity": (80, 90), "ph": (6.0, 7.0), "rainfall": (40, 55)},
    "muskmelon":   {"N": (80, 120), "P": (5, 20),   "K": (45, 55),  "temperature": (25, 30), "humidity": (85, 95), "ph": (6.0, 7.0), "rainfall": (20, 30)},
    "apple":       {"N": (0, 20),   "P": (120, 145),"K": (195, 205),"temperature": (18, 25), "humidity": (90, 100),"ph": (5.5, 6.5), "rainfall": (100, 125)},
    "orange":      {"N": (0, 20),   "P": (5, 20),   "K": (5, 15),   "temperature": (15, 30), "humidity": (90, 100),"ph": (6.0, 7.5), "rainfall": (100, 120)},
    "papaya":      {"N": (30, 70),  "P": (45, 70),  "K": (45, 55),  "temperature": (23, 35), "humidity": (85, 95), "ph": (6.0, 7.0), "rainfall": (100, 180)},
    "coconut":     {"N": (0, 30),   "P": (5, 30),   "K": (25, 35),  "temperature": (25, 30), "humidity": (90, 100),"ph": (5.5, 7.0), "rainfall": (150, 230)},
    "cotton":      {"N": (100, 140),"P": (35, 60),  "K": (15, 25),  "temperature": (22, 28), "humidity": (75, 85), "ph": (5.5, 7.0), "rainfall": (60, 100)},
    "jute":        {"N": (60, 100), "P": (40, 80),  "K": (40, 120), "temperature": (24, 32), "humidity": (70, 95), "ph": (5.5, 7.0), "rainfall": (150, 350)},
    "coffee":      {"N": (30, 70),  "P": (20, 60),  "K": (120, 200),"temperature": (18, 25), "humidity": (70, 95), "ph": (5.5, 6.5), "rainfall": (150, 350)},
}


# ---------------------------------------------------------------------------
# Synthetic dataset generation (same logic as the original notebook)
# ---------------------------------------------------------------------------

def generate_simulated_data(num_samples=2200, random_state=42):
    """Generates a synthetic agro-climatic dataset for the demo crops.

    Crops with an explicit profile in CROP_PROFILES get realistic-looking
    ranges; all other crops fall back to a broad random range so every
    class in CROPS still has training examples.
    """
    rng = np.random.RandomState(random_state)
    rows = []
    for _ in range(num_samples):
        crop = rng.choice(CROPS)
        profile = CROP_PROFILES.get(crop)
        if profile:
            N = int(rng.randint(profile["N"][0], profile["N"][1] + 1))
            P = int(rng.randint(profile["P"][0], profile["P"][1] + 1))
            K = int(rng.randint(profile["K"][0], profile["K"][1] + 1))
            temperature = float(rng.uniform(*profile["temperature"]))
            humidity = float(rng.uniform(*profile["humidity"]))
            ph = float(rng.uniform(*profile["ph"]))
            rainfall = float(rng.uniform(*profile["rainfall"]))
        else:
            N = int(rng.randint(0, 140))
            P = int(rng.randint(5, 145))
            K = int(rng.randint(5, 205))
            temperature = float(rng.uniform(15.0, 40.0))
            humidity = float(rng.uniform(20.0, 95.0))
            ph = float(rng.uniform(5.5, 9.0))
            rainfall = float(rng.uniform(50.0, 300.0))
        rows.append([N, P, K, round(temperature, 2), round(humidity, 2),
                     round(ph, 2), round(rainfall, 2), crop])
    return pd.DataFrame(rows, columns=FEATURES + ["crop_label"])


def synthetic_yield(df, random_state=42):
    """Synthetic yield (tons/ha) target used to train the per-crop yield
    regressors."""
    rng = np.random.RandomState(random_state)
    base = {crop: (1.0 + 0.1 * (i % 5)) for i, crop in enumerate(CROPS)}
    yields = []
    for _, row in df.iterrows():
        crop = row["crop_label"]
        val = (base[crop]
               + 0.02 * row["N"]
               + 0.01 * row["K"]
               + 0.005 * (row["rainfall"] / 10)
               - 0.01 * abs(row["ph"] - 6.5))
        val += rng.normal(0, 0.5)
        yields.append(max(0.2, round(val, 2)))
    return yields


def simulate_price_series(seed=42):
    """Synthetic daily price history for each crop over DAYS_HISTORY days."""
    rng = np.random.RandomState(seed)
    prices = {}
    for crop in CROPS:
        base_price = 100 + 10 * (hash(crop) % 7)
        noise = rng.normal(0, 3, DAYS_HISTORY).cumsum()
        trend = np.linspace(0, rng.normal(0, 2), DAYS_HISTORY)
        series = base_price + trend + noise + rng.normal(0, 5)
        dates = pd.date_range(end=datetime.today(), periods=DAYS_HISTORY)
        prices[crop] = pd.Series(series, index=dates).round(2)
    return prices


# ---------------------------------------------------------------------------
# Business-logic helpers (cost / yield / price / profit)
# ---------------------------------------------------------------------------

def estimate_input_cost(current_features, target_crop):
    if isinstance(current_features, (list, tuple, np.ndarray)):
        cur = dict(zip(FEATURES, current_features))
    else:
        cur = current_features

    profile = CROP_PROFILES.get(target_crop)
    if profile:
        targ = {
            "N": (profile["N"][0] + profile["N"][1]) / 2,
            "P": (profile["P"][0] + profile["P"][1]) / 2,
            "K": (profile["K"][0] + profile["K"][1]) / 2,
        }
    else:
        targ = {"N": 60, "P": 40, "K": 60}
    n_needed = max(0, targ["N"] - cur["N"])
    p_needed = max(0, targ["P"] - cur["P"])
    k_needed = max(0, targ["K"] - cur["K"])
    fert_cost = (n_needed * FERT_COST_PER_UNIT_N
                 + p_needed * FERT_COST_PER_UNIT_P
                 + k_needed * FERT_COST_PER_UNIT_K)
    return round(DEFAULT_FIXED_COST + fert_cost + LABOR_COST, 2)


def predict_yield_for_crop(crop, input_features, crop_yield_models, rng=None):
    rng = rng or np.random.RandomState()
    model = crop_yield_models.get(crop)
    X_input = np.array(input_features).reshape(1, -1)
    if model is not None:
        yhat = float(model.predict(X_input)[0])
    else:
        N, P, K, temp, hum, ph, rain = input_features
        yhat = 1.0 + 0.02 * N + 0.01 * K + 0.005 * (rain / 10) - 0.01 * abs(ph - 6.5)
        yhat += rng.normal(0, 0.2)
    return max(0.1, round(yhat, 2))


def forecast_price_at_harvest(crop, price_models, price_histories,
                               days_to_harvest=FUTURE_DAYS_TO_HARVEST):
    model = price_models.get(crop)
    if model is None:
        return float(price_histories[crop].iloc[-1])
    idx_future = np.array([[len(price_histories[crop]) + days_to_harvest]])
    return float(model.predict(idx_future)[0])
