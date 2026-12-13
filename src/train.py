"""Train, tune, compare, and persist Multiple Linear Regression and Random Forest models."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.config import FEATURE_COLUMNS, MODELS_DIR, RANDOM_STATE
from src.data_prep import (
    build_preprocessor,
    load_and_clean_data,
    resolve_dataset_path,
    split_dataset,
)


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R² regression metrics."""
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def compute_slice_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate error across score bands to inspect bias or uneven failure modes."""
    y_arr = np.asarray(y_true)
    bands = [
        ("Below 65", y_arr < 65),
        ("65 to 75", (y_arr >= 65) & (y_arr <= 75)),
        ("Above 75", y_arr > 75),
    ]
    slices = []
    for label, mask in bands:
        count = int(mask.sum())
        if count == 0:
            continue
        slices.append(
            {
                "band": label,
                "count": count,
                "mae": round(float(mean_absolute_error(y_arr[mask], y_pred[mask])), 4),
                "rmse": round(float(root_mean_squared_error(y_arr[mask], y_pred[mask])), 4),
            }
        )
    return slices


def evaluate_pipeline(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Measure CV, train, validation, and test metrics plus latency for a fitted pipeline."""
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_rmse = -cross_val_score(
        pipeline, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
    )

    val_pred = pipeline.predict(X_val)
    start_inf = time.perf_counter()
    test_pred = pipeline.predict(X_test)
    inf_ms = (time.perf_counter() - start_inf) * 1000.0

    train_pred = pipeline.predict(X_train)

    return {
        "name": name,
        "cv_rmse_mean": round(float(cv_rmse.mean()), 4),
        "cv_rmse_std": round(float(cv_rmse.std()), 4),
        "train": compute_metrics(y_train, train_pred),
        "validation": compute_metrics(y_val, val_pred),
        "test": compute_metrics(y_test, test_pred),
        "test_slices": compute_slice_metrics(y_test, test_pred),
        "test_inference_ms": round(float(inf_ms), 3),
        "test_actual_sample": [float(v) for v in y_test.iloc[:100]],
        "test_pred_sample": [round(float(v), 3) for v in test_pred[:100]],
    }


def extract_linear_coefficients(lr_pipeline: Pipeline) -> dict[str, float]:
    """Return unscaled marginal score change per +1 unit of each input feature."""
    scaler = lr_pipeline.named_steps["prep"].named_steps["scaler"]
    model = lr_pipeline.named_steps["model"]
    unscaled_coefs = model.coef_ / scaler.scale_
    return {
        feature: round(float(coef), 4)
        for feature, coef in zip(FEATURE_COLUMNS, unscaled_coefs)
    }


def train_and_compare(
    csv_path: str | Path | None = None,
    allow_demo: bool = True,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Run the full training, tuning, comparison, and model-saving workflow."""
    dataset_path, is_demo = resolve_dataset_path(csv_path, allow_demo=allow_demo)
    df_clean, cleaning_report = load_and_clean_data(dataset_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(df_clean)

    # 1. Naive mean baseline
    baseline = Pipeline([("prep", build_preprocessor()), ("model", DummyRegressor(strategy="mean"))])
    baseline.fit(X_train, y_train)
    baseline_val = compute_metrics(y_val, baseline.predict(X_val))
    baseline_test = compute_metrics(y_test, baseline.predict(X_test))

    # 2. Primary Algorithm: Multiple Linear Regression
    lr_pipeline = Pipeline([("prep", build_preprocessor()), ("model", LinearRegression())])
    t0 = time.perf_counter()
    lr_pipeline.fit(X_train, y_train)
    lr_fit_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    lr_report = evaluate_pipeline(
        "Multiple Linear Regression", lr_pipeline, X_train, y_train, X_val, y_val, X_test, y_test
    )
    lr_report["fit_time_ms"] = lr_fit_ms
    lr_report["feature_coefficients_per_unit"] = extract_linear_coefficients(lr_pipeline)

    # 3. Comparative Algorithm: Random Forest Regressor (regularized via CV grid search)
    rf_base = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("model", RandomForestRegressor(random_state=RANDOM_STATE)),
        ]
    )
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [6, 10, None],
        "model__min_samples_leaf": [2, 5],
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        rf_base,
        param_grid=param_grid,
        cv=cv,
        scoring="neg_root_mean_squared_error",
    )
    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    rf_fit_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rf_pipeline = search.best_estimator_

    rf_report = evaluate_pipeline(
        "Random Forest Regressor", rf_pipeline, X_train, y_train, X_val, y_val, X_test, y_test
    )
    rf_report["fit_time_ms"] = rf_fit_ms
    rf_report["best_params"] = search.best_params_
    rf_report["feature_importances"] = {
        feature: round(float(imp), 4)
        for feature, imp in zip(
            FEATURE_COLUMNS, rf_pipeline.named_steps["model"].feature_importances_
        )
    }

    # Select winning model strictly using Validation RMSE
    if lr_report["validation"]["rmse"] <= rf_report["validation"]["rmse"]:
        best_model_name = "Multiple Linear Regression"
        best_pipeline = lr_pipeline
    else:
        best_model_name = "Random Forest Regressor"
        best_pipeline = rf_pipeline

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(lr_pipeline, models_dir / "linear_regression.joblib")
    joblib.dump(rf_pipeline, models_dir / "random_forest.joblib")
    joblib.dump(best_pipeline, models_dir / "best_model.joblib")

    report = {
        "is_demo_dataset": is_demo,
        "cleaning_report": cleaning_report,
        "split_sizes": {
            "train": len(X_train),
            "validation": len(X_val),
            "test": len(X_test),
        },
        "baseline_mean": {
            "validation": baseline_val,
            "test": baseline_test,
        },
        "models": {
            "linear_regression": lr_report,
            "random_forest": rf_report,
        },
        "best_model_by_val_rmse": best_model_name,
    }
    (models_dir / "metrics_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare student performance models.")
    parser.add_argument("--csv", type=str, default=None, help="Path to StudentPerformanceFactors.csv")
    parser.add_argument(
        "--strict-real",
        action="store_true",
        help="Fail instead of generating a synthetic demo CSV if no raw CSV is present.",
    )
    args = parser.parse_args()

    report = train_and_compare(csv_path=args.csv, allow_demo=not args.strict_real)
    print(f"Dataset: {report['cleaning_report']['source_file']} (demo={report['is_demo_dataset']})")
    print(f"Splits: {report['split_sizes']}")
    for key in ("linear_regression", "random_forest"):
        m = report["models"][key]
        print(
            f"{m['name']}: Val RMSE={m['validation']['rmse']}, "
            f"Test RMSE={m['test']['rmse']}, Test R2={m['test']['r2']}"
        )
    print(f"Selected best model (by Validation RMSE): {report['best_model_by_val_rmse']}")


if __name__ == "__main__":
    main()
