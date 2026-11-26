import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from .config import FEATURE_COLUMNS, TARGET_COLUMN, RANDOM_STATE, MODEL_DIR, REPORT_DIR
from .data import load_dataset
from .modeling import regression_metrics
from .predict import load_trained_model

def main():
    frame = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        frame[FEATURE_COLUMNS], frame[TARGET_COLUMN], test_size=0.2, random_state=RANDOM_STATE
    )
    model = load_trained_model()
    predictions = model.predict(X_test)
    metrics = regression_metrics(y_test, predictions)
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2))
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, predictions, alpha=0.65)
    plt.plot([0, 100], [0, 100], linestyle="--")
    plt.xlim(0, 100); plt.ylim(0, 100)
    plt.xlabel("Actual FinalScore"); plt.ylabel("Predicted FinalScore")
    plt.title("Actual vs Predicted — held-out synthetic data")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "actual_vs_predicted.png", dpi=160)
    print("Evaluation:", metrics)
    print("Saved reports/evaluation_metrics.json and reports/actual_vs_predicted.png")

if __name__ == "__main__":
    main()
