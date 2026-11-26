import argparse
import json
import joblib
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from .config import FEATURE_COLUMNS, TARGET_COLUMN, RANDOM_STATE, MODEL_DIR, REPORT_DIR
from .data import load_dataset
from .ann import build_ann

def main():
    parser = argparse.ArgumentParser(description="Train the optional TensorFlow ANN model.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    frame = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        frame[FEATURE_COLUMNS], frame[TARGET_COLUMN],
        test_size=0.2, random_state=RANDOM_STATE
    )
    # Scaler ko sirf training data par fit karte hain to avoid data leakage.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train_scaled, y_train, test_size=0.2, random_state=RANDOM_STATE
    )
    model = build_ann(input_dim=len(FEATURE_COLUMNS))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=20, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=8, min_lr=1e-6
        ),
    ]
    history = model.fit(
        X_fit, y_fit, validation_data=(X_val, y_val),
        epochs=args.epochs, batch_size=args.batch_size,
        callbacks=callbacks, verbose=1
    )
    predictions = model.predict(X_test_scaled, verbose=0).reshape(-1)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
        "dataset_note": "Synthetic data only; not real-world student outcome validation."
    }
    MODEL_DIR.mkdir(exist_ok=True); REPORT_DIR.mkdir(exist_ok=True)
    model.save(MODEL_DIR / "student_performance_ann.keras")
    joblib.dump(scaler, MODEL_DIR / "student_performance_ann_scaler.joblib")
    (REPORT_DIR / "ann_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("ANN holdout metrics:", metrics)
    print("Saved ANN and scaler under models/.")

if __name__ == "__main__":
    main()
