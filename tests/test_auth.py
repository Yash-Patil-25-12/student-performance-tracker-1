"""Unit tests for student authentication, profile persistence, and progress logs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.auth import (
    authenticate_student,
    delete_progress_snapshot,
    ensure_demo_student,
    get_progress_history,
    load_student_profile,
    log_progress_snapshot,
    register_student,
    save_student_profile,
)


class TestStudentAuthAndStorage(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_students.db"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_register_and_authenticate_student(self) -> None:
        ok, _, account = register_student(
            username="Priya_S",
            full_name="Priya Sharma",
            password="securepass123",
            email="priya@college.edu",
            db_path=self.db_path,
        )
        self.assertTrue(ok)
        self.assertIsNotNone(account)
        assert account is not None
        self.assertEqual(account.username, "priya_s")

        auth_ok, _, loaded = authenticate_student("priya_s", "securepass123", db_path=self.db_path)
        self.assertTrue(auth_ok)
        self.assertEqual(loaded, account)

        bad_ok, _, bad_account = authenticate_student("priya_s", "wrongpass", db_path=self.db_path)
        self.assertFalse(bad_ok)
        self.assertIsNone(bad_account)

    def test_duplicate_username_rejected(self) -> None:
        register_student("rahul01", "Rahul Verma", "pass1234", db_path=self.db_path)
        ok, msg, account = register_student("rahul01", "Rahul V", "pass1234", db_path=self.db_path)
        self.assertFalse(ok)
        self.assertIsNone(account)
        self.assertIn("already taken", msg)

    def test_profile_and_progress_history_lifecycle(self) -> None:
        demo = ensure_demo_student(db_path=self.db_path)
        save_student_profile(
            demo.id,
            hours_studied=22.0,
            attendance=88.0,
            previous_scores=72.0,
            sleep_hours=7.5,
            target_marks=84.0,
            db_path=self.db_path,
        )
        profile = load_student_profile(demo.id, db_path=self.db_path)
        self.assertIsNotNone(profile)
        assert profile is not None
        self.assertEqual(profile["hours_studied"], 22.0)
        self.assertEqual(profile["target_marks"], 84.0)

        log_id = log_progress_snapshot(
            student_id=demo.id,
            scenario_name="Balanced Plan",
            hours_studied=24.0,
            attendance=90.0,
            previous_scores=72.0,
            sleep_hours=7.5,
            predicted_score=74.5,
            target_marks=84.0,
            note="Week 1 check-in",
            db_path=self.db_path,
        )
        history = get_progress_history(demo.id, db_path=self.db_path)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["id"], log_id)
        self.assertEqual(history[0]["note"], "Week 1 check-in")

        deleted = delete_progress_snapshot(demo.id, log_id, db_path=self.db_path)
        self.assertTrue(deleted)
        self.assertEqual(get_progress_history(demo.id, db_path=self.db_path), [])


if __name__ == "__main__":
    unittest.main()
