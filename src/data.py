from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMN


def load_dataset(path=DATA_PATH):
    """Load and validate the tabular student-performance dataset."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    frame = pd.read_csv(path)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    frame = frame[required].copy()
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if frame.isna().any().any():
        bad = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"Dataset contains missing or non-numeric values in: {bad}")

    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Dataset contains NaN or infinite values.")
    if frame.empty:
        raise ValueError("Dataset is empty.")
    if (frame[FEATURE_COLUMNS] < 0).any().any():
        raise ValueError("Input features must be non-negative.")

    # Time-based features cannot exceed the number of hours in a day.
    for column in ["StudyHours", "SleepHours"]:
        if not frame[column].between(0, 24).all():
            raise ValueError(f"{column} must be between 0 and 24.")

    for bounded in ["Attendance", "PreviousScore"]:
        if not frame[bounded].between(0, 100).all():
            raise ValueError(f"{bounded} must be between 0 and 100.")

    if not frame[TARGET_COLUMN].between(0, 100).all():
        raise ValueError("FinalScore must be between 0 and 100.")

    return frame
