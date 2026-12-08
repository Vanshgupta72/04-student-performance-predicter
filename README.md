# Student Performance Predictor

[![CI](https://github.com/Vanshgupta72/04-student-performance-predicter/actions/workflows/ci.yml/badge.svg)](https://github.com/Vanshgupta72/04-student-performance-predicter/actions/workflows/ci.yml)

A reproducible tabular regression project that estimates a student's final score from four inputs: study hours, attendance, sleep hours and previous score. The repository preserves the original ANN experiments and adds a tested, CPU-friendly scikit-learn baseline workflow.

> **Important dataset limitation:** `data/student_performance.csv` is synthetic. It was generated from a hand-written formula with random noise and a score cap of 100. It is useful for learning regression workflows, not for claiming real-world student prediction accuracy or making decisions about actual students.

## Features

- Dataset schema, numeric, missing-value and finite-value validation.
- Reproducible train/holdout split (`random_state=42`).
- Comparison of ExtraTrees, Random Forest and HistGradientBoosting regressors.
- MAE, RMSE and R² reporting; best model selected by holdout MAE.
- Saved inference model and JSON metrics.
- CLI prediction for one student or a CSV batch.
- Actual-vs-predicted evaluation plot.
- Original Keras models, scalers, Keras Tuner trials and original scripts preserved in `legacy/`.

## Machine-learning workflow

```mermaid
flowchart TD
    A[Synthetic student performance CSV] --> B[Schema and value validation]
    B --> C[Reproducible train / holdout split]
    C --> D[Compare ExtraTrees, Random Forest, HistGradientBoosting]
    D --> E[Select model by holdout MAE]
    E --> F[Save model and metrics]
    F --> G[CLI single-row or CSV batch prediction]
    F --> H[Evaluation reports and plots]
```

The included dataset is synthetic and formula-generated. The workflow demonstrates reproducible model selection; it does not establish real-world student-performance validity.

## Project layout

```text
.
├── data/student_performance.csv
├── src/
│   ├── config.py
│   ├── data.py
│   ├── modeling.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluate.py
│   └── create_dataset.py
├── models/                 # generated model artifact
├── reports/                # generated metrics and plots
├── tests/
├── legacy/                 # supplied scripts, models and tuning history
├── train.py
├── predict.py
├── analysis.py
├── requirements.txt
└── requirements-ann.txt
```

## Setup (PowerShell)

Python 3.10 or 3.11 is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train and evaluate

```powershell
python train.py
python analysis.py
```

Training compares three tree-based regressors using the same 80/20 holdout split and saves the selected model to `models/student_performance_model.joblib`. Metrics are written to `reports/training_metrics.json`; evaluation creates `reports/evaluation_metrics.json` and `reports/actual_vs_predicted.png`.

## Predict

Single student:

```powershell
python predict.py --study-hours 7 --attendance 85 --sleep-hours 7 --previous-score 75
```

Batch CSV (must contain the four feature columns):

```powershell
python predict.py --input-csv data/new_students_example.csv --output-csv reports/predictions.csv
```

Example CSV:

```csv
StudyHours,Attendance,SleepHours,PreviousScore
7,85,7,75
5,72,6,60
```

## Recreate synthetic data

The generator refuses to overwrite an existing dataset unless explicitly authorized:

```powershell
python -m src.create_dataset --output data/sample_synthetic.csv --rows 1000
```

To intentionally replace the default dataset:

```powershell
python -m src.create_dataset --output data/student_performance.csv --overwrite
```

## Optional TensorFlow ANN workflow

The project also includes a clean ANN implementation matching the original project's neural-network direction. It is separate from the default, verified CPU baseline:

```powershell
pip install -r requirements-ann.txt
python train_ann.py --epochs 200 --batch-size 32
python predict_ann.py --study-hours 7 --attendance 85 --sleep-hours 7 --previous-score 75
```

The ANN scaler is fitted only on the training split, and early stopping uses a validation split. TensorFlow was unavailable in the packaging environment, so this optional path was syntax-checked but not executed.

## Original ANN experiments (optional)

The supplied Keras ANN models and 20-trial Bayesian tuner history are preserved in `legacy/`. They are not used by the verified baseline pipeline. To work with TensorFlow/Keras Tuner, install the optional stack:

```powershell
pip install -r requirements-ann.txt
```

The original training scripts are retained as `.original` files in `legacy/`; their old absolute assumptions and dependency gaps are not the recommended entry points. TensorFlow training and loading of the historical `.keras`/`.pkl` artifacts were not verified in the packaging environment.

## Validation

Run automated tests:

```powershell
pip install pytest
pytest -q
```

The current dataset is generated, so reported metrics quantify how well a model approximates its synthetic generating process. For meaningful research or deployment, replace it with consented, representative, ethically collected student data; document its source, license, cohort, collection period and target definition; and evaluate on a genuinely separate cohort/time period. Do not use this prototype to label, rank, discipline or make high-impact decisions about students.
