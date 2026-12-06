from flask import Flask, request, jsonify, send_from_directory
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import load_or_train, predict_patient, FEATURES

app = Flask(__name__, static_folder=str(BASE_DIR / "frontend"), static_url_path="")

@app.get("/")
def home():
    return send_from_directory(BASE_DIR / "frontend", "index.html")

@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "project": "Heart Disease Prediction DNN"})

@app.get("/api/metrics")
def metrics():
    _, _, result = load_or_train()
    return jsonify(result)

@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    try:
        values = {}
        for feature in FEATURES:
            if feature not in payload:
                return jsonify({"error": f"Missing field: {feature}"}), 400
            values[feature] = float(payload[feature])
        result = predict_patient(values)
        result["message"] = ("Model indicates a possible risk pattern in this demo."
                             if result["prediction"] else
                             "Model did not identify the demo risk pattern.")
        return jsonify(result)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction service failed. Check server logs."}), 500

if __name__ == "__main__":
    # Train once at startup so the first prediction is not unexpectedly slow.
    load_or_train()
    app.run(host="0.0.0.0", port=5000, debug=False)
