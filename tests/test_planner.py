"""Automated tests for data prep, training pipeline, planner, and what-if engine."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import PLANNER_BOUNDS
from src.data_prep import generate_demo_dataset, load_and_clean_data, split_dataset
from src.planner import (
    StudentProfile,
    build_weekly_schedule,
    format_plan_markdown,
    get_habit_health,
    get_readiness_tier,
    predict_score,
    recommend_improvement_scenarios,
    what_if_analysis,
)
from src.train import train_and_compare


class TestStudentImprovementPlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.demo_csv = Path(cls._tmpdir.name) / "demo.csv"
        cls.models_dir = Path(cls._tmpdir.name) / "models"
        generate_demo_dataset(cls.demo_csv, n_samples=400, seed=42)
        cls.report = train_and_compare(
            csv_path=cls.demo_csv, allow_demo=False, models_dir=cls.models_dir
        )

        import joblib

        cls.lr_model = joblib.load(cls.models_dir / "linear_regression.joblib")
        cls.rf_model = joblib.load(cls.models_dir / "random_forest.joblib")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_cleaning_and_leakage_free_split_sizes(self) -> None:
        df, report = load_and_clean_data(self.demo_csv)
        self.assertGreater(len(df), 350)
        self.assertEqual(report["dropped_missing_target"], 0)
        X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(df)
        self.assertEqual(len(X_train) + len(X_val) + len(X_test), len(df))
        self.assertEqual(len(y_train), len(X_train))

    def test_models_outperform_baseline(self) -> None:
        baseline_rmse = self.report["baseline_mean"]["validation"]["rmse"]
        lr_rmse = self.report["models"]["linear_regression"]["validation"]["rmse"]
        rf_rmse = self.report["models"]["random_forest"]["validation"]["rmse"]
        self.assertLess(lr_rmse, baseline_rmse)
        self.assertLess(rf_rmse, baseline_rmse)

    def test_target_met_case(self) -> None:
        strong_student = StudentProfile(
            hours_studied=30, attendance=95, previous_scores=90, sleep_hours=8.0
        )
        pred = predict_score(self.lr_model, strong_student)
        plan = recommend_improvement_scenarios(self.lr_model, strong_student, target_marks=pred - 5)
        self.assertEqual(plan["status"], "target_met")
        self.assertEqual(plan["scenarios"], [])

    def test_achievable_scenarios_respect_bounds_and_immutable_history(self) -> None:
        profile = StudentProfile(
            hours_studied=10, attendance=70, previous_scores=65, sleep_hours=6.0
        )
        current = predict_score(self.lr_model, profile)
        plan = recommend_improvement_scenarios(self.lr_model, profile, target_marks=current + 6.0)
        self.assertEqual(plan["status"], "achievable")
        self.assertGreaterEqual(len(plan["scenarios"]), 1)

        for sc in plan["scenarios"]:
            self.assertEqual(sc["previous_scores"], 65.0)
            self.assertGreaterEqual(sc["predicted_score"], current + 6.0)
            self.assertLessEqual(sc["hours_studied"], PLANNER_BOUNDS["Hours_Studied"][1])
            self.assertLessEqual(sc["attendance"], PLANNER_BOUNDS["Attendance"][1])
            self.assertGreaterEqual(sc["sleep_hours"], PLANNER_BOUNDS["Sleep_Hours"][0])
            self.assertLessEqual(sc["sleep_hours"], PLANNER_BOUNDS["Sleep_Hours"][1])
            self.assertGreaterEqual(len(sc["coaching_tips"]), 3)

        checklist = format_plan_markdown("Alex Rivera", plan["scenarios"][0], current + 6.0)
        self.assertIn("Alex Rivera", checklist)
        self.assertIn("Action Checklist", checklist)
        self.assertIn("Suggested 7-Day Schedule", checklist)

    def test_weekly_schedule_and_readiness_helpers(self) -> None:
        schedule = build_weekly_schedule(hours_studied=21.0, sleep_hours=7.5)
        self.assertEqual(len(schedule), 7)
        self.assertEqual(schedule[0]["Day"], "Monday")

        tier, _, _ = get_readiness_tier(78.0)
        self.assertEqual(tier, "Dean's Trajectory")

        habits = get_habit_health(
            StudentProfile(hours_studied=22.0, attendance=88.0, previous_scores=70.0, sleep_hours=7.5)
        )
        self.assertEqual(len(habits), 3)
        self.assertEqual([h["status"] for h in habits], ["Strong", "Strong", "Optimal"])

    def test_unreachable_target_returns_best_effort(self) -> None:
        profile = StudentProfile(
            hours_studied=10, attendance=70, previous_scores=45, sleep_hours=6.0
        )
        plan = recommend_improvement_scenarios(self.rf_model, profile, target_marks=99.0)
        self.assertEqual(plan["status"], "partially_achievable")
        self.assertEqual(len(plan["scenarios"]), 1)
        self.assertEqual(plan["scenarios"][0]["scenario"], "Best-Effort Plan")

    def test_what_if_analysis_keeps_previous_scores_fixed(self) -> None:
        profile = StudentProfile(
            hours_studied=15, attendance=75, previous_scores=70, sleep_hours=7.0
        )
        res = what_if_analysis(self.lr_model, profile, study_delta=5.0, attendance_delta=10.0)
        self.assertEqual(res["adjusted_profile"]["previous_scores"], 70.0)
        self.assertGreater(res["adjusted_score"], res["baseline_score"])


if __name__ == "__main__":
    unittest.main()
