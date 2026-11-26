import argparse
from pathlib import Path
import joblib
import pandas as pd
from .config import MODEL_DIR, FEATURE_COLUMNS
from .data import load_dataset

def load_trained_model(model_path=None):
    path = Path(model_path) if model_path else MODEL_DIR / "student_performance_model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found at {path}. Run `python train.py` first.")
    return joblib.load(path)

def predict_records(records, model=None):
    model = model or load_trained_model()
    frame = pd.DataFrame(records)
    missing = [col for col in FEATURE_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Missing prediction features: {missing}")
    frame = frame[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if frame.isna().any().any():
        raise ValueError("Prediction inputs must be numeric and non-empty.")
    if (frame < 0).any().any():
        raise ValueError("Prediction inputs must be non-negative.")
    for bounded in ["Attendance", "PreviousScore"]:
        if not frame[bounded].between(0, 100).all():
            raise ValueError(f"{bounded} must be between 0 and 100.")
    predictions = model.predict(frame)
    frame["PredictedScore"] = predictions.clip(0, 100)
    return frame

def main():
    parser = argparse.ArgumentParser(description="Predict student final scores from study/attendance features.")
    parser.add_argument("--input-csv", help="CSV containing StudyHours, Attendance, SleepHours, PreviousScore.")
    parser.add_argument("--output-csv", help="Optional path to save prediction results.")
    parser.add_argument("--study-hours", type=float)
    parser.add_argument("--attendance", type=float)
    parser.add_argument("--sleep-hours", type=float)
    parser.add_argument("--previous-score", type=float)
    parser.add_argument("--model", help="Optional model joblib path.")
    args = parser.parse_args()
    if args.input_csv:
        records = pd.read_csv(args.input_csv)
    else:
        values = [args.study_hours, args.attendance, args.sleep_hours, args.previous_score]
        if any(v is None for v in values):
            parser.error("Provide --input-csv OR all four single-student feature arguments.")
        records = pd.DataFrame([dict(zip(FEATURE_COLUMNS, values))])
    result = predict_records(records, load_trained_model(args.model))
    print(result.to_string(index=False))
    if args.output_csv:
        result.to_csv(args.output_csv, index=False)
        print(f"Saved predictions to {args.output_csv}")

if __name__ == "__main__":
    main()
