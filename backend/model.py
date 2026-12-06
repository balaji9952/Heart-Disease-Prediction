from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "dataset" / "heart_disease_demo.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "heart_disease_model.keras"
SCALER_PATH = MODEL_DIR / "scaler.joblib"

FEATURES = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach",
            "exang","oldpeak","slope","ca","thal"]

def train_model():
    """Train an educational DNN using the included synthetic demo dataset."""
    data = pd.read_csv(DATA_PATH)
    X = data[FEATURES].astype("float32")
    y = data["target"].astype("int32")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = keras.Sequential([
        layers.Input(shape=(len(FEATURES),)),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(8, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X_train_scaled, y_train, epochs=45, batch_size=8, verbose=0,
              validation_split=0.15)
    loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
    predictions = (model.predict(X_test_scaled, verbose=0).ravel() >= 0.5).astype(int)
    cm = confusion_matrix(y_test, predictions, labels=[0,1]).tolist()

    MODEL_DIR.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    metrics = {
        "accuracy": round(float(accuracy) * 100, 1),
        "confusion_matrix": cm,
        "report": classification_report(y_test, predictions, labels=[0,1],
                                        target_names=["No indication","Indication"],
                                        output_dict=True, zero_division=0),
        "test_samples": int(len(y_test)),
        "dataset_type": "synthetic_demo"
    }
    joblib.dump(metrics, MODEL_DIR / "metrics.joblib")
    return model, scaler, metrics

def load_or_train():
    if MODEL_PATH.exists() and SCALER_PATH.exists():
        model = keras.models.load_model(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        metrics_path = MODEL_DIR / "metrics.joblib"
        metrics = joblib.load(metrics_path) if metrics_path.exists() else {}
        return model, scaler, metrics
    return train_model()

def predict_patient(values):
    model, scaler, _ = load_or_train()
    row = pd.DataFrame([[values[k] for k in FEATURES]], columns=FEATURES)
    scaled = scaler.transform(row)
    probability = float(model.predict(scaled, verbose=0)[0][0])
    return {"prediction": int(probability >= 0.5),
            "probability": round(probability * 100, 1)}
