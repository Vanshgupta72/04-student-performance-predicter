import argparse
from .data import load_dataset
from .modeling import train_and_compare, save_artifacts

def main():
    parser = argparse.ArgumentParser(description="Train and compare tabular regression baselines.")
    parser.add_argument("--data", default=None, help="CSV path (defaults to data/student_performance.csv).")
    args = parser.parse_args()
    frame = load_dataset(args.data) if args.data else load_dataset()
    model, name, results, split = train_and_compare(frame)
    _, X_test, _, y_test = split
    model_path, report = save_artifacts(model, name, results, X_test, y_test)
    print(f"Dataset rows: {len(frame)}")
    print(f"Selected model: {name}")
    print(f"Saved model: {model_path}")
    print("\nHoldout comparison:")
    for model_name, metrics in results.items():
        print(f"{model_name:22s} MAE={metrics['mae']:.4f} RMSE={metrics['rmse']:.4f} R2={metrics['r2']:.4f}")
    print("\nIMPORTANT: these are synthetic-data results, not evidence of real-world student prediction accuracy.")

if __name__ == "__main__":
    main()
