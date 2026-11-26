"""Generate the project's illustrative synthetic dataset."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .config import DATA_PATH

def generate_dataset(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    study_hours = rng.uniform(1, 10, n)
    attendance = rng.uniform(50, 100, n)
    sleep_hours = rng.uniform(4, 9, n)
    previous_score = rng.uniform(40, 95, n)
    final_score = (
        5 * study_hours + 0.3 * attendance + 2 * sleep_hours
        + 0.5 * previous_score + rng.normal(0, 5, n)
    )
    final_score = np.clip(final_score, 0, 100)
    return pd.DataFrame({
        "StudyHours": study_hours, "Attendance": attendance,
        "SleepHours": sleep_hours, "PreviousScore": previous_score,
        "FinalScore": final_score
    })

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DATA_PATH))
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing CSV.")
    args = parser.parse_args()
    if args.rows < 20:
        parser.error("--rows must be at least 20.")
    path = Path(args.output)
    if path.exists() and not args.overwrite:
        parser.error(f"{path} already exists. Choose another --output or pass --overwrite.")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = generate_dataset(args.rows, args.seed)
    data.to_csv(path, index=False)
    print(f"Created {len(data)} synthetic rows at {path}")

if __name__ == "__main__":
    main()
