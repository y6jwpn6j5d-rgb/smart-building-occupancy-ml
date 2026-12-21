# Smart Building Occupancy Detector: website for the ONE universal model (notebook sections 5.9 and 6.5)
# Run from the project folder:   python3 webapp/app.py   then open http://127.0.0.1:8000
# (Port 8000, not 5000: on a Mac, port 5000 is taken by "AirPlay Receiver".)
#
# How the page works
#   GET  /             -> the page (results and example rooms come from the saved model file)
#   POST /api/predict  -> the browser sends the four readings, the saved model answers (JSON)
# Every prediction on the page is made here, in Python, by the model saved by the notebook.

from pathlib import Path

import math
import os
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent.parent              # the project folder (one level above webapp/)
MODEL_FILE = ROOT / "models" / "universal_occupancy_model.joblib"
PORT = int(os.environ.get("PORT", 8000))                    # another port: PORT=8080 python3 webapp/app.py

# ------------------------------------------------------------------ 1. load the model saved in section 6.5
if not MODEL_FILE.exists():
    sys.exit(f"Model file not found: {MODEL_FILE}\nRun the notebook first (section 6.5 saves the universal model).")
try:
    model = joblib.load(MODEL_FILE)
except Exception as problem:
    sys.exit(f"Could not load the model: {problem}\n"
             f"Your scikit-learn is {sklearn.__version__}; the model was saved with "
             f"scikit-learn 1.10.0. Fix: pip3 install scikit-learn==1.10.0 "
             f"(or re-run the notebook, which saves a new model with your version).")

pipeline = model["pipeline"]
FEATURES = model["features"]                                # ["temperature", "humidity", "light_log", "co2"]

# Names and units shown on the page
LABELS = {"temperature": "Temperature", "humidity": "Humidity", "light_log": "Light", "co2": "CO₂"}
UNITS = {"temperature": "°C", "humidity": "%", "light_log": "lux", "co2": "ppm"}

# Valid ranges: the same as section 3.3.7 of the notebook
RANGES = {"temperature": (0, 50), "humidity": (0, 100), "light": (0, 100000), "co2": (300, 5000)}

WEBAPP = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(WEBAPP / "templates"), static_folder=str(WEBAPP / "static"))


# ------------------------------------------------------------------ 2. prediction (same as predict_any_room in 6.5)
def make_row(temperature, humidity, light_lux, co2):
    # One table row with the features in the saved order; light is used as log(1 + lux), as in the notebook
    values = {"temperature": temperature, "humidity": humidity, "light_log": np.log1p(light_lux), "co2": co2}
    return pd.DataFrame([[values[feature] for feature in FEATURES]], columns=FEATURES)


def predict_any_room(temperature, humidity, light_lux, co2):
    # Returns (class, probability of occupied)
    one_row = make_row(temperature, humidity, light_lux, co2)
    probability = float(pipeline.predict_proba(one_row)[0, 1])
    predicted_class = int(pipeline.predict(one_row)[0])
    return predicted_class, probability


# ------------------------------------------------------------------ 3. explanation (only for Logistic Regression)
def explain(temperature, humidity, light_lux, co2):
    # Logistic Regression: score = intercept + sum of coefficient * scaled value; probability = 1 / (1 + e^-score).
    # The part "coefficient * scaled value" of each sensor shows how much that sensor pushes towards
    # occupied (positive) or empty (negative). Scaled value = (value - training mean) / training std (StandardScaler).
    if model["algorithm"] != "Logistic Regression":
        return None
    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["model"]
    one_row = make_row(temperature, humidity, light_lux, co2)
    parts = []
    score = float(classifier.intercept_[0])
    for index, feature in enumerate(FEATURES):
        value = float(one_row[feature].iloc[0])
        scaled = (value - scaler.mean_[index]) / scaler.scale_[index]
        contribution = classifier.coef_[0][index] * scaled
        score = score + contribution
        parts.append({"feature": feature, "label": LABELS[feature], "scaled": round(float(scaled), 3),
                      "coefficient": round(float(classifier.coef_[0][index]), 3),
                      "contribution": round(float(contribution), 3)})
    intercept = float(classifier.intercept_[0])
    return {"intercept": round(intercept, 3), "score": round(score, 3),
            "probability_check": round(1 / (1 + math.exp(-score)), 4), "parts": parts}


def read_reading(data, name):
    # Read one reading from the browser's JSON and check its range
    try:
        value = float(data.get(name))
    except (TypeError, ValueError):
        raise ValueError(f"{name}: please type a number")
    low, high = RANGES[name]
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low:,} and {high:,}")
    return value


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        temperature = read_reading(data, "temperature")
        humidity = read_reading(data, "humidity")
        light = read_reading(data, "light")
        co2 = read_reading(data, "co2")
    except ValueError as problem:
        return jsonify({"error": str(problem)}), 400
    predicted_class, probability = predict_any_room(temperature, humidity, light, co2)
    return jsonify({"occupied": predicted_class == 1, "label": "Occupied" if predicted_class == 1 else "Empty",
                    "probability": round(probability, 4), "threshold": model["threshold"],
                    "explanation": explain(temperature, humidity, light, co2)})


# ------------------------------------------------------------------ 4. the page
@app.route("/")
def home():
    # Real held-out test moments saved by the notebook (6.5), predicted now by the loaded model
    examples = []
    for number, example in enumerate(model.get("examples", [])):
        predicted_class, probability = predict_any_room(example["temperature"], example["humidity"],
                                                        example["light"], example["co2"])
        examples.append(dict(example, number=number, predicted=predicted_class, probability=round(probability * 100, 1),
                             correct=predicted_class == example["true label"]))

    # Leave-one-building-out results (5.9.4)
    buildings = []
    for name, f1 in model["leave-one-building-out test F1"].items():
        buildings.append({"name": name, "universal": f1, "own": model.get("own model test F1", {}).get(name),
                          "baseline": model.get("hour baseline test F1", {}).get(name)})

    info = {"algorithm": model["algorithm"], "hyperparameters": model["hyperparameters"],
            "trained_on": model["trained on"], "left_out": model["left out (weak)"],
            "rows_per_dataset": model["rows per dataset"],
            "mean_f1": model["mean leave-one-building-out test F1"],
            "mean_balanced_accuracy": model["mean leave-one-building-out balanced accuracy"],
            "created": model["created"], "versions": model["versions"], "threshold": model["threshold"]}
    return render_template("index.html", info=info, examples=examples, buildings=buildings,
                           strength=model.get("dataset strength", []),
                           algorithms=model.get("algorithm comparison", []),
                           correct=sum(1 for example in examples if example["correct"]))


if __name__ == "__main__":
    print(f"Open http://127.0.0.1:{PORT} in your browser (stop with Ctrl+C)")
    app.run(host="0.0.0.0", port=PORT)
