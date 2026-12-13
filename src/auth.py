"""Local student authentication, profile persistence, and progress history."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.config import STUDENTS_DB_PATH

PBKDF2_ITERATIONS = 120_000


@dataclass(frozen=True)
class StudentAccount:
    """Represents an authenticated student account."""

    id: int
    username: str
    full_name: str
    email: str


@contextmanager
def _connect(db_path: Path = STUDENTS_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection, handle transaction commit/rollback, and always close."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = STUDENTS_DB_PATH) -> None:
    """Create student, profile, and progress history tables if they do not exist."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL DEFAULT '',
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS student_profiles (
                student_id INTEGER PRIMARY KEY,
                hours_studied REAL NOT NULL,
                attendance REAL NOT NULL,
                previous_scores REAL NOT NULL,
                sleep_hours REAL NOT NULL,
                target_marks REAL NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS progress_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                scenario_name TEXT NOT NULL,
                hours_studied REAL NOT NULL,
                attendance REAL NOT NULL,
                previous_scores REAL NOT NULL,
                sleep_hours REAL NOT NULL,
                predicted_score REAL NOT NULL,
                target_marks REAL NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                logged_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );
            """
        )


def _hash_password(password: str, salt: str) -> str:
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return digest.hex()


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")


def register_student(
    username: str,
    full_name: str,
    password: str,
    email: str = "",
    db_path: Path = STUDENTS_DB_PATH,
) -> tuple[bool, str, StudentAccount | None]:
    """Create a new student account with salted PBKDF2 password hashing."""
    init_db(db_path)
    clean_username = username.strip().lower()
    clean_name = full_name.strip()
    clean_email = email.strip()

    if len(clean_username) < 3:
        return False, "Username must be at least 3 characters long.", None
    if not clean_username.replace("_", "").replace(".", "").isalnum():
        return False, "Username can only use letters, numbers, dots, or underscores.", None
    if len(clean_name) < 2:
        return False, "Please enter your full name.", None
    if len(password) < 6:
        return False, "Password must be at least 6 characters long.", None

    salt = secrets.token_hex(16)
    password_hash = _hash_password(password, salt)

    try:
        with _connect(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO students (username, full_name, email, password_hash, salt, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (clean_username, clean_name, clean_email, password_hash, salt, _now_iso()),
            )
            student_id = int(cursor.lastrowid)
    except sqlite3.IntegrityError:
        return False, f"The username '{clean_username}' is already taken.", None

    account = StudentAccount(
        id=student_id,
        username=clean_username,
        full_name=clean_name,
        email=clean_email,
    )
    return True, f"Welcome aboard, {clean_name}! Your account is ready.", account


def authenticate_student(
    username: str,
    password: str,
    db_path: Path = STUDENTS_DB_PATH,
) -> tuple[bool, str, StudentAccount | None]:
    """Verify student credentials and return the account on success."""
    init_db(db_path)
    clean_username = username.strip().lower()
    if not clean_username or not password:
        return False, "Please enter both your username and password.", None

    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, full_name, email, password_hash, salt FROM students WHERE username = ?",
            (clean_username,),
        ).fetchone()

    if row is None:
        return False, "Invalid username or password.", None

    candidate_hash = _hash_password(password, row["salt"])
    if not hmac.compare_digest(candidate_hash, row["password_hash"]):
        return False, "Invalid username or password.", None

    account = StudentAccount(
        id=int(row["id"]),
        username=str(row["username"]),
        full_name=str(row["full_name"]),
        email=str(row["email"]),
    )
    return True, f"Welcome back, {account.full_name}!", account


def ensure_demo_student(db_path: Path = STUDENTS_DB_PATH) -> StudentAccount:
    """Create or fetch a built-in demo student account for quick exploration."""
    init_db(db_path)
    ok, _, account = authenticate_student("alex_demo", "student123", db_path=db_path)
    if ok and account is not None:
        return account

    _, _, created = register_student(
        username="alex_demo",
        full_name="Alex Rivera",
        password="student123",
        email="alex.rivera@student.edu",
        db_path=db_path,
    )
    assert created is not None
    save_student_profile(
        created.id,
        hours_studied=16.0,
        attendance=75.0,
        previous_scores=68.0,
        sleep_hours=6.5,
        target_marks=80.0,
        db_path=db_path,
    )
    return created


def save_student_profile(
    student_id: int,
    hours_studied: float,
    attendance: float,
    previous_scores: float,
    sleep_hours: float,
    target_marks: float,
    db_path: Path = STUDENTS_DB_PATH,
) -> None:
    """Save or update a student's latest slider settings."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO student_profiles (
                student_id, hours_studied, attendance, previous_scores,
                sleep_hours, target_marks, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(student_id) DO UPDATE SET
                hours_studied = excluded.hours_studied,
                attendance = excluded.attendance,
                previous_scores = excluded.previous_scores,
                sleep_hours = excluded.sleep_hours,
                target_marks = excluded.target_marks,
                updated_at = excluded.updated_at
            """,
            (
                student_id,
                float(hours_studied),
                float(attendance),
                float(previous_scores),
                float(sleep_hours),
                float(target_marks),
                _now_iso(),
            ),
        )


def load_student_profile(
    student_id: int,
    db_path: Path = STUDENTS_DB_PATH,
) -> dict[str, Any] | None:
    """Load the saved profile for a student, or None if not saved yet."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT hours_studied, attendance, previous_scores, sleep_hours, target_marks, updated_at
            FROM student_profiles
            WHERE student_id = ?
            """,
            (student_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def log_progress_snapshot(
    student_id: int,
    scenario_name: str,
    hours_studied: float,
    attendance: float,
    previous_scores: float,
    sleep_hours: float,
    predicted_score: float,
    target_marks: float,
    note: str = "",
    db_path: Path = STUDENTS_DB_PATH,
) -> int:
    """Record a target plan or weekly check-in snapshot for a student."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO progress_logs (
                student_id, scenario_name, hours_studied, attendance,
                previous_scores, sleep_hours, predicted_score, target_marks, note, logged_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                scenario_name.strip() or "Current Baseline",
                float(hours_studied),
                float(attendance),
                float(previous_scores),
                float(sleep_hours),
                float(predicted_score),
                float(target_marks),
                note.strip(),
                _now_iso(),
            ),
        )
        return int(cursor.lastrowid)


def get_progress_history(
    student_id: int,
    db_path: Path = STUDENTS_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch a student's saved snapshots ordered newest first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, scenario_name, hours_studied, attendance, previous_scores,
                   sleep_hours, predicted_score, target_marks, note, logged_at
            FROM progress_logs
            WHERE student_id = ?
            ORDER BY id DESC
            """,
            (student_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_progress_snapshot(
    student_id: int,
    log_id: int,
    db_path: Path = STUDENTS_DB_PATH,
) -> bool:
    """Delete a specific progress snapshot owned by the student."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM progress_logs WHERE id = ? AND student_id = ?",
            (log_id, student_id),
        )
        return cursor.rowcount > 0
