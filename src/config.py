"""Shared configuration, feature schema, and domain bounds."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"
MODELS_DIR = PROJECT_ROOT / "models"
STUDENTS_DB_PATH = PROJECT_ROOT / "data" / "students.db"

DEFAULT_RAW_CSV = DATA_RAW_DIR / "StudentPerformanceFactors.csv"
DEMO_CSV = DATA_SAMPLE_DIR / "demo_student_performance.csv"

FEATURE_COLUMNS = [
    "Hours_Studied",
    "Attendance",
    "Previous_Scores",
    "Sleep_Hours",
]
TARGET_COLUMN = "Exam_Score"

ACTIONABLE_FEATURES = ["Hours_Studied", "Attendance", "Sleep_Hours"]
IMMUTABLE_FEATURES = ["Previous_Scores"]

# Valid domain ranges used for data cleaning and planner bounds
DATA_BOUNDS = {
    "Hours_Studied": (0.0, 60.0),
    "Attendance": (0.0, 100.0),
    "Previous_Scores": (0.0, 100.0),
    "Sleep_Hours": (0.0, 24.0),
    "Exam_Score": (0.0, 100.0),
}

# Realistic healthy bounds for improvement recommendations
PLANNER_BOUNDS = {
    "Hours_Studied": (1.0, 45.0),  # hours per week
    "Attendance": (50.0, 100.0),   # percentage
    "Sleep_Hours": (6.0, 9.0),     # healthy nightly sleep hours
}

RANDOM_STATE = 42
