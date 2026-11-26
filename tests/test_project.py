import numpy as np
import pandas as pd
import pytest
from src.data import load_dataset
from src.modeling import candidate_models, regression_metrics, train_and_compare
from src.predict import predict_records
from src.config import FEATURE_COLUMNS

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
    assert all(np.isfinite(list(v.values())).all() for v in results.values())
    assert hasattr(model, "predict")

def test_prediction_input_validation():
    class Dummy:
        def predict(self, x): return np.array([55.0] * len(x))
    record = dict(zip(FEATURE_COLUMNS, [5, 80, 7, 70]))
    result = predict_records([record], model=Dummy())
    assert result.loc[0, "PredictedScore"] == 55
    with pytest.raises(ValueError, match="Missing prediction features"):
        predict_records([{"StudyHours": 5}], model=Dummy())
    invalid = dict(zip(FEATURE_COLUMNS, [5, 120, 7, 70]))
    with pytest.raises(ValueError, match="Attendance must be between"):
        predict_records([invalid], model=Dummy())
