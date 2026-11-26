import argparse
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from src.config import FEATURE_COLUMNS, MODEL_DIR

def main():
    parser = argparse.ArgumentParser(description="Predict using the optional trained ANN.")
    parser.add_argument("--study-hours", type=float, required=True)
    parser.add_argument("--attendance", type=float, required=True)
    parser.add_argument("--sleep-hours", type=float, required=True)
    parser.add_argument("--previous-score", type=float, required=True)
    args = parser.parse_args()
    model_path = MODEL_DIR / "student_performance_ann.keras"
    scaler_path = MODEL_DIR / "student_performance_ann_scaler.joblib"
    if not model_path.exists() or not scaler_path.exists():
        parser.error("ANN artifacts missing. Run `python train_ann.py` first.")
    row = pd.DataFrame([[
        args.study_hours, args.attendance, args.sleep_hours, args.previous_score
    ]], columns=FEATURE_COLUMNS)
    if not np.isfinite(row.to_numpy()).all() or (row < 0).any().any():
        parser.error("Features must be finite and non-negative.")
    scaler = joblib.load(scaler_path)
    model = tf.keras.models.load_model(model_path)
    scaled = scaler.transform(row)
    prediction = float(model.predict(scaled, verbose=0).reshape(-1)[0])
    print(f"Predicted FinalScore: {np.clip(prediction, 0, 100):.2f}")

if __name__ == "__main__":
    main()
