from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "student_performance.csv"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"
FEATURE_COLUMNS = ["StudyHours", "Attendance", "SleepHours", "PreviousScore"]
TARGET_COLUMN = "FinalScore"
RANDOM_STATE = 42
