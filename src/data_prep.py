"""Dataset loading, validation, cleaning, and leakage-free splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATA_BOUNDS,
    DATA_RAW_DIR,
    DEFAULT_RAW_CSV,
    DEMO_CSV,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
)


def generate_demo_dataset(
    output_path: Path = DEMO_CSV,
    n_samples: int = 1500,
    seed: int = RANDOM_STATE,
) -> Path:
    """Create a synthetic demo CSV matching the Kaggle Student Performance Factors schema."""
    rng = np.random.default_rng(seed)
    hours_studied = np.clip(rng.normal(20, 6, n_samples), 1, 44).round().astype(int)
    attendance = np.clip(rng.normal(80, 11, n_samples), 50, 100).round().astype(int)
    previous_scores = np.clip(rng.normal(74, 14, n_samples), 40, 100).round().astype(int)
    sleep_hours = np.clip(rng.normal(7.0, 1.3, n_samples), 4, 10).round().astype(int)

    # Realistic score relationship with mild non-linear sleep optimum around 7-8 hours
    sleep_effect = -0.35 * (sleep_hours - 7.5) ** 2 + 1.5
    noise = rng.normal(0, 2.2, n_samples)
    exam_score = (
        34.0
        + 0.30 * hours_studied
        + 0.21 * attendance
        + 0.14 * previous_scores
        + sleep_effect
        + noise
    )
    exam_score = np.clip(exam_score, 40, 100).round().astype(int)

    df = pd.DataFrame(
        {
            "Hours_Studied": hours_studied,
            "Attendance": attendance,
            "Previous_Scores": previous_scores,
            "Sleep_Hours": sleep_hours,
            "Exam_Score": exam_score,
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def resolve_dataset_path(
    csv_path: str | Path | None = None,
    allow_demo: bool = True,
) -> tuple[Path, bool]:
    """Locate the dataset CSV, falling back to a synthetic demo file if permitted."""
    if csv_path is not None:
        candidate = Path(csv_path)
        if not candidate.exists():
            raise FileNotFoundError(f"Dataset not found at: {candidate}")
        return candidate, False

    if DEFAULT_RAW_CSV.exists():
        return DEFAULT_RAW_CSV, False

    raw_csvs = sorted(DATA_RAW_DIR.glob("*.csv"))
    if raw_csvs:
        return raw_csvs[0], False

    if allow_demo:
        if not DEMO_CSV.exists():
            generate_demo_dataset(DEMO_CSV)
        return DEMO_CSV, True

    raise FileNotFoundError(
        f"No CSV found in {DATA_RAW_DIR}. Download 'StudentPerformanceFactors.csv' "
        "from Kaggle and place it in data/raw/."
    )


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load CSV, validate required columns, remove invalid target/out-of-range rows."""
    df_raw = pd.read_csv(csv_path)
    required_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [col for col in required_cols if col not in df_raw.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns in {csv_path.name}: {missing_cols}. "
            f"Found columns: {list(df_raw.columns)}"
        )

    df = df_raw[required_cols].copy()
    initial_rows = len(df)
    missing_by_col = {col: int(df[col].isna().sum()) for col in required_cols}

    # Coerce numeric columns cleanly; non-numeric entries become NaN
    for col in required_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows missing the target score or duplicate records
    missing_target_rows = int(df[TARGET_COLUMN].isna().sum())
    df = df.dropna(subset=[TARGET_COLUMN])

    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates()

    # Filter out physically impossible / out-of-domain rows
    out_of_bounds_mask = pd.Series(False, index=df.index)
    for col, (low, high) in DATA_BOUNDS.items():
        non_null = df[col].notna()
        out_of_bounds_mask |= non_null & ((df[col] < low) | (df[col] > high))

    out_of_bounds_rows = int(out_of_bounds_mask.sum())
    df = df.loc[~out_of_bounds_mask].reset_index(drop=True)

    cleaning_report = {
        "source_file": str(csv_path),
        "initial_rows": initial_rows,
        "missing_by_column": missing_by_col,
        "dropped_missing_target": missing_target_rows,
        "dropped_duplicates": duplicate_rows,
        "dropped_out_of_bounds": out_of_bounds_rows,
        "final_rows": len(df),
    }
    return df, cleaning_report


def split_dataset(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split into train, validation, and test sets before fitting any preprocessors."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=relative_val_size, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor() -> Pipeline:
    """Create preprocessing pipeline (median imputation + standardization)."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
