import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS
from src.data import load_dataset
from src.modeling import candidate_models, regression_metrics, train_and_compare
from src.predict import predict_records


def test_dataset_has_expected_schema_and_valid_values():
    frame = load_dataset()
    assert len(frame) == 1000
    assert list(frame.columns) == FEATURE_COLUMNS + ["FinalScore"]
    assert np.isfinite(frame.to_numpy()).all()


def test_dataset_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"StudyHours": [2], "FinalScore": [50]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required"):
        load_dataset(path)


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_dataset_rejects_infinite_time_values(tmp_path, value):
    path = tmp_path / "invalid.csv"
    pd.DataFrame(
        {
            "StudyHours": [value],
            "Attendance": [80],
            "SleepHours": [7],
            "PreviousScore": [70],
            "FinalScore": [75],
        }
    ).to_csv(path, index=False)
    with pytest.raises(ValueError, match="NaN or infinite"):
        load_dataset(path)


@pytest.mark.parametrize("column", ["StudyHours", "SleepHours"])
def test_dataset_rejects_time_values_over_24_hours(tmp_path, column):
    row = {
        "StudyHours": 5,
        "Attendance": 80,
        "SleepHours": 7,
        "PreviousScore": 70,
        "FinalScore": 75,
    }
    row[column] = 25
    path = tmp_path / "invalid-hours.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    with pytest.raises(ValueError, match=f"{column} must be between 0 and 24"):
        load_dataset(path)


def test_metrics_are_correct():
    result = regression_metrics([10, 20], [12, 18])
    assert result["mae"] == 2
    assert result["rmse"] == 2
    assert result["r2"] == pytest.approx(0.84)


def test_train_and_compare_returns_fitted_model():
    frame = load_dataset()
    model, name, results, split = train_and_compare(frame)
    assert name in results
    assert set(results) == {"ExtraTrees", "RandomForest", "HistGradientBoosting"}
    assert all(np.isfinite(list(values.values())).all() for values in results.values())
    assert hasattr(model, "predict")


def test_prediction_input_validation():
    class Dummy:
        def predict(self, x):
            return np.array([55.0] * len(x))

    record = dict(zip(FEATURE_COLUMNS, [5, 80, 7, 70]))
    result = predict_records([record], model=Dummy())
    assert result.loc[0, "PredictedScore"] == 55

    with pytest.raises(ValueError, match="Missing prediction features"):
        predict_records([{"StudyHours": 5}], model=Dummy())

    invalid = dict(zip(FEATURE_COLUMNS, [5, 120, 7, 70]))
    with pytest.raises(ValueError, match="Attendance must be between"):
        predict_records([invalid], model=Dummy())


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_prediction_rejects_non_finite_features(value):
    record = dict(zip(FEATURE_COLUMNS, [5, 80, 7, 70]))
    record["StudyHours"] = value
    with pytest.raises(ValueError, match="finite numeric values"):
        predict_records([record], model=object())


@pytest.mark.parametrize("column", ["StudyHours", "SleepHours"])
def test_prediction_rejects_more_than_24_hours(column):
    record = dict(zip(FEATURE_COLUMNS, [5, 80, 7, 70]))
    record[column] = 25
    with pytest.raises(ValueError, match=f"{column} must be between 0 and 24"):
        predict_records([record], model=object())


def test_prediction_rejects_empty_batch():
    with pytest.raises(ValueError, match="At least one prediction"):
        predict_records([], model=object())


def test_prediction_rejects_non_finite_model_output():
    class BadModel:
        def predict(self, x):
            return np.full(len(x), np.inf)

    record = dict(zip(FEATURE_COLUMNS, [5, 80, 7, 70]))
    with pytest.raises(ValueError, match="non-finite predictions"):
        predict_records([record], model=BadModel())
