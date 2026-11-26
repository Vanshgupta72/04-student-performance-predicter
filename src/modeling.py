import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from .config import FEATURE_COLUMNS, TARGET_COLUMN, RANDOM_STATE, MODEL_DIR, REPORT_DIR

def split_data(frame, test_size=0.2, random_state=RANDOM_STATE):
    X = frame[FEATURE_COLUMNS]
    y = frame[TARGET_COLUMN]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def candidate_models():
    return {
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=400, min_samples_leaf=2, max_features=1.0,
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, max_features=1.0,
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.06, l2_regularization=0.1,
            random_state=RANDOM_STATE
        ),
    }

def regression_metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }

def train_and_compare(frame):
    X_train, X_test, y_train, y_test = split_data(frame)
    results, fitted = {}, {}
    for name, estimator in candidate_models().items():
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        results[name] = regression_metrics(y_test, pred)
        fitted[name] = estimator
    best_name = min(results, key=lambda name: results[name]["mae"])
    return fitted[best_name], best_name, results, (X_train, X_test, y_train, y_test)

def save_artifacts(model, model_name, results, X_test, y_test):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "student_performance_model.joblib"
    joblib.dump(model, model_path)
    predictions = model.predict(X_test)
    report = {
        "model": model_name,
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "random_state": RANDOM_STATE,
        "test_size": 0.2,
        "selected_model_metrics": regression_metrics(y_test, predictions),
        "model_comparison": results,
        "dataset_note": "The supplied CSV is synthetic; these metrics measure fit to its generated formula, not real student outcomes."
    }
    (REPORT_DIR / "training_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return model_path, report
