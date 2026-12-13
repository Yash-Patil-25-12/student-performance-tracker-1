"""Target-based personalised student improvement planner and what-if analyzer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, PLANNER_BOUNDS


@dataclass(frozen=True)
class StudentProfile:
    """Snapshot of a student's current study habits and prior academic record."""

    hours_studied: float
    attendance: float
    previous_scores: float
    sleep_hours: float

    def to_dataframe(self) -> pd.DataFrame:
        """Convert profile into a single-row DataFrame aligned with model features."""
        return pd.DataFrame(
            [
                {
                    "Hours_Studied": float(self.hours_studied),
                    "Attendance": float(self.attendance),
                    "Previous_Scores": float(self.previous_scores),
                    "Sleep_Hours": float(self.sleep_hours),
                }
            ],
            columns=FEATURE_COLUMNS,
        )


def _clamp(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def predict_score(model: Any, profile: StudentProfile) -> float:
    """Predict an exam score within [0, 100] for a single student profile."""
    raw_prediction = float(model.predict(profile.to_dataframe())[0])
    return round(_clamp(raw_prediction, 0.0, 100.0), 2)


def what_if_analysis(
    model: Any,
    profile: StudentProfile,
    study_delta: float = 0.0,
    attendance_delta: float = 0.0,
    sleep_delta: float = 0.0,
) -> dict[str, Any]:
    """Simulate habit adjustments while keeping past exam history unchanged."""
    baseline_score = predict_score(model, profile)
    adjusted = StudentProfile(
        hours_studied=_clamp(profile.hours_studied + study_delta, *PLANNER_BOUNDS["Hours_Studied"]),
        attendance=_clamp(profile.attendance + attendance_delta, *PLANNER_BOUNDS["Attendance"]),
        previous_scores=profile.previous_scores,
        sleep_hours=_clamp(profile.sleep_hours + sleep_delta, *PLANNER_BOUNDS["Sleep_Hours"]),
    )
    adjusted_score = predict_score(model, adjusted)
    return {
        "baseline_score": baseline_score,
        "adjusted_score": adjusted_score,
        "score_delta": round(adjusted_score - baseline_score, 2),
        "adjusted_profile": asdict(adjusted),
    }


def _build_candidate_grid(profile: StudentProfile) -> pd.DataFrame:
    """Build realistic combinations of study hours, attendance, and sleep."""
    study_low, study_high = PLANNER_BOUNDS["Hours_Studied"]
    att_low, att_high = PLANNER_BOUNDS["Attendance"]
    sleep_low, sleep_high = PLANNER_BOUNDS["Sleep_Hours"]

    # Never suggest decreasing current study hours or attendance when aiming higher
    start_study = _clamp(profile.hours_studied, study_low, study_high)
    study_vals = sorted(
        {round(float(start_study), 1)}
        | {float(v) for v in range(int(np.ceil(start_study)), int(study_high) + 1, 1)}
        | {study_high}
    )

    start_att = _clamp(profile.attendance, att_low, att_high)
    att_vals = sorted(
        {round(float(start_att), 1)}
        | {float(v) for v in range(int(np.ceil(start_att)), int(att_high) + 1, 2)}
        | {att_high}
    )

    current_sleep_clamped = round(_clamp(profile.sleep_hours, sleep_low, sleep_high), 1)
    sleep_vals = sorted({current_sleep_clamped, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0})

    grid = np.array(np.meshgrid(study_vals, att_vals, sleep_vals)).T.reshape(-1, 3)
    candidates = pd.DataFrame(grid, columns=["Hours_Studied", "Attendance", "Sleep_Hours"])
    candidates["Previous_Scores"] = float(profile.previous_scores)
    return candidates[FEATURE_COLUMNS]


def build_coaching_tips(
    hours_studied: float,
    attendance: float,
    sleep_hours: float,
    delta_study: float,
    delta_attendance: float,
    delta_sleep: float,
) -> list[str]:
    """Turn numeric habit changes into practical, student-friendly weekly habits."""
    tips: list[str] = []

    if delta_study > 0.2:
        extra_daily_mins = int(round((delta_study * 60) / 7))
        tips.append(
            f"Add about {extra_daily_mins} minutes of focused study per day "
            f"(+{delta_study:.1f} hrs/week to reach {hours_studied:.1f} hrs/week)."
        )
    else:
        tips.append(f"Keep your current study rhythm steady at {hours_studied:.1f} hrs/week.")

    if delta_attendance > 0.5:
        tips.append(
            f"Lift class attendance by +{delta_attendance:.0f}% to reach {attendance:.0f}% "
            "(try not to miss more than 1 class every few weeks)."
        )
    else:
        tips.append(f"Maintain your solid {attendance:.0f}% class attendance.")

    if abs(delta_sleep) >= 0.3:
        direction = "Aim for a bit more rest" if delta_sleep > 0 else "Keep a consistent schedule"
        tips.append(
            f"{direction}: target {sleep_hours:.1f} hours of sleep per night "
            f"({delta_sleep:+.1f} hrs from your current routine)."
        )
    else:
        tips.append(f"Stick with your healthy {sleep_hours:.1f}-hour nightly sleep routine.")

    return tips


def _format_scenario(
    name: str,
    description: str,
    row: pd.Series,
    profile: StudentProfile,
) -> dict[str, Any]:
    """Package a candidate row into a readable recommendation for the student."""
    target_study = round(float(row["Hours_Studied"]), 1)
    target_att = round(float(row["Attendance"]), 1)
    target_sleep = round(float(row["Sleep_Hours"]), 1)

    d_study = round(float(row["Hours_Studied"] - profile.hours_studied), 1)
    d_att = round(float(row["Attendance"] - profile.attendance), 1)
    d_sleep = round(float(row["Sleep_Hours"] - profile.sleep_hours), 1)

    return {
        "scenario": name,
        "strategy": description,
        "hours_studied": target_study,
        "attendance": target_att,
        "sleep_hours": target_sleep,
        "previous_scores": round(float(profile.previous_scores), 1),
        "delta_hours_studied": d_study,
        "delta_attendance": d_att,
        "delta_sleep_hours": d_sleep,
        "predicted_score": round(float(row["predicted_score"]), 2),
        "coaching_tips": build_coaching_tips(
            target_study, target_att, target_sleep, d_study, d_att, d_sleep
        ),
    }


def build_weekly_schedule(hours_studied: float, sleep_hours: float) -> list[dict[str, str]]:
    """Distribute weekly study hours into a realistic 7-day student routine."""
    total_hours = max(1.0, float(hours_studied))
    # Slightly lighter load on Sunday for review and recovery
    weights = [1.05, 1.1, 1.05, 1.1, 1.0, 1.0, 0.7]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    focus_themes = [
        "Core Concepts & Lecture Notes",
        "Practice Problems & Active Recall",
        "Difficult Topics Deep Dive",
        "Timed Drills & Past Questions",
        "Weekly Synthesis & Flashcards",
        "Mock Quiz & Error Review",
        "Light Recap & Week Ahead Prep",
    ]
    weight_sum = sum(weights)
    schedule: list[dict[str, str]] = []
    for day, weight, theme in zip(days, weights, focus_themes):
        day_hours = round(total_hours * (weight / weight_sum), 1)
        schedule.append(
            {
                "Day": day,
                "Study Block": f"{day_hours:.1f} hrs",
                "Focus": theme,
                "Sleep Target": f"{sleep_hours:.1f} hrs",
            }
        )
    return schedule


def get_readiness_tier(predicted_score: float) -> tuple[str, str, str]:
    """Return a motivating tier label, color hex, and short summary for a score."""
    if predicted_score >= 85:
        return "Peak Distinction", "#059669", "Strong momentum across study, attendance, and recovery."
    if predicted_score >= 75:
        return "Dean's Trajectory", "#4F46E5", "Well-positioned for high performance with steady habits."
    if predicted_score >= 65:
        return "Rising Momentum", "#0284C7", "Solid base — targeted habit tweaks can unlock big gains."
    return "Foundation Builder", "#D97706", "High upside ahead by locking in attendance and study blocks."


def get_habit_health(profile: StudentProfile) -> list[dict[str, str]]:
    """Evaluate each actionable habit against healthy student benchmarks."""
    study_status = (
        ("Strong", "#059669", "Consistent weekly study cadence")
        if profile.hours_studied >= 20
        else ("Building", "#0284C7", "Room to add focused daily blocks")
        if profile.hours_studied >= 12
        else ("Needs Boost", "#D97706", "Low weekly study time limits score ceiling")
    )
    att_status = (
        ("Strong", "#059669", "Reliable class presence")
        if profile.attendance >= 85
        else ("Moderate", "#0284C7", "Attending more classes lifts score steadily")
        if profile.attendance >= 70
        else ("At Risk", "#DC2626", "Missed classes are holding back exam readiness")
    )
    sleep_status = (
        ("Optimal", "#059669", "Healthy 7–9 hr recovery window")
        if 7.0 <= profile.sleep_hours <= 9.0
        else ("Borderline", "#D97706", "Aim for 7.0–8.5 hrs for peak retention")
    )
    return [
        {"habit": "Study Load", "value": f"{profile.hours_studied:.0f} hrs/wk", "status": study_status[0], "color": study_status[1], "note": study_status[2]},
        {"habit": "Attendance", "value": f"{profile.attendance:.0f}%", "status": att_status[0], "color": att_status[1], "note": att_status[2]},
        {"habit": "Nightly Sleep", "value": f"{profile.sleep_hours:.1f} hrs", "status": sleep_status[0], "color": sleep_status[1], "note": sleep_status[2]},
    ]


def format_plan_markdown(
    student_name: str,
    scenario: dict[str, Any],
    target_marks: float,
) -> str:
    """Create a downloadable Markdown study checklist for a chosen scenario."""
    tips_block = "\n".join(f"- [ ] {tip}" for tip in scenario.get("coaching_tips", []))
    schedule_rows = build_weekly_schedule(scenario["hours_studied"], scenario["sleep_hours"])
    schedule_lines = "\n".join(
        f"| {row['Day']} | {row['Study Block']} | {row['Focus']} | {row['Sleep Target']} |"
        for row in schedule_rows
    )
    return (
        f"# Personalised Study Action Plan — {student_name}\n\n"
        f"**Chosen Strategy:** {scenario['scenario']}\n"
        f"**Why this plan:** {scenario['strategy']}\n\n"
        f"## Score Outlook\n"
        f"- **Target Marks:** {target_marks:.1f}\n"
        f"- **Projected Marks:** {scenario['predicted_score']:.2f}\n\n"
        f"## Weekly Targets\n"
        f"- **Study Hours / Week:** {scenario['hours_studied']} ({scenario['delta_hours_studied']:+.1f})\n"
        f"- **Class Attendance:** {scenario['attendance']}% ({scenario['delta_attendance']:+.1f}%)\n"
        f"- **Nightly Sleep:** {scenario['sleep_hours']} hrs ({scenario['delta_sleep_hours']:+.1f} hrs)\n"
        f"- **Previous Scores (Fixed):** {scenario['previous_scores']}\n\n"
        f"## Your Action Checklist\n"
        f"{tips_block}\n\n"
        f"## Suggested 7-Day Schedule\n"
        f"| Day | Study Block | Focus | Sleep Target |\n"
        f"|---|---|---|---|\n"
        f"{schedule_lines}\n"
    )


def recommend_improvement_scenarios(
    model: Any,
    profile: StudentProfile,
    target_marks: float,
) -> dict[str, Any]:
    """Generate realistic, personalised habit scenarios to help reach target_marks."""
    target_clamped = _clamp(target_marks, 0.0, 100.0)
    current_score = predict_score(model, profile)
    gap = round(target_clamped - current_score, 2)

    if current_score >= target_clamped:
        return {
            "status": "target_met",
            "current_score": current_score,
            "target_marks": target_clamped,
            "gap": 0.0,
            "max_achievable_score": current_score,
            "message": (
                f"Great news — your projected score ({current_score}) already meets or exceeds "
                f"your goal ({target_clamped}). Keep up your current routine!"
            ),
            "scenarios": [],
        }

    candidates = _build_candidate_grid(profile)
    candidates["predicted_score"] = np.clip(model.predict(candidates), 0.0, 100.0)
    candidates["d_study"] = np.maximum(0.0, candidates["Hours_Studied"] - profile.hours_studied)
    candidates["d_att"] = np.maximum(0.0, candidates["Attendance"] - profile.attendance)
    candidates["d_sleep"] = np.abs(candidates["Sleep_Hours"] - profile.sleep_hours)

    # Normalize each habit change by a typical stretch budget so effort is comparable
    candidates["effort"] = (
        (candidates["d_study"] / 15.0) ** 2
        + (candidates["d_att"] / 20.0) ** 2
        + (candidates["d_sleep"] / 2.0) ** 2
    )

    max_achievable = round(float(candidates["predicted_score"].max()), 2)
    feasible = candidates[candidates["predicted_score"] >= target_clamped].copy()

    if feasible.empty:
        best_row = candidates.sort_values(
            by=["predicted_score", "effort"], ascending=[False, True]
        ).iloc[0]
        return {
            "status": "partially_achievable",
            "current_score": current_score,
            "target_marks": target_clamped,
            "gap": gap,
            "max_achievable_score": max_achievable,
            "message": (
                f"Reaching {target_clamped} in one step goes beyond the realistic ceiling "
                f"({max_achievable}) given your past scores and healthy habit limits. "
                "Here is the strongest achievable plan to get you as close as possible."
            ),
            "scenarios": [
                _format_scenario(
                    "Best-Effort Plan",
                    "Gets you to the highest realistic score without sacrificing healthy sleep.",
                    best_row,
                    profile,
                )
            ],
        }

    balanced_row = feasible.sort_values(by=["effort", "predicted_score"], ascending=[True, False]).iloc[0]
    study_focused_row = feasible.sort_values(
        by=["d_att", "d_sleep", "d_study", "effort"], ascending=[True, True, True, True]
    ).iloc[0]
    habit_focused_row = feasible.sort_values(
        by=["d_study", "d_att", "effort"], ascending=[True, True, True]
    ).iloc[0]

    candidates_to_show = [
        (
            "Balanced Plan",
            "Spreads small, sustainable improvements across study time, attendance, and sleep.",
            balanced_row,
        ),
        (
            "Study-Focused Plan",
            "Reaches your goal mainly through extra study hours while keeping other habits steady.",
            study_focused_row,
        ),
        (
            "Attendance & Habit Plan",
            "Minimizes extra study hours by making the most of class attendance and consistent rest.",
            habit_focused_row,
        ),
    ]

    scenarios: list[dict[str, Any]] = []
    seen_keys: set[tuple[float, float, float]] = set()
    for title, desc, row in candidates_to_show:
        key = (
            round(float(row["Hours_Studied"]), 1),
            round(float(row["Attendance"]), 1),
            round(float(row["Sleep_Hours"]), 1),
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        scenarios.append(_format_scenario(title, desc, row, profile))

    return {
        "status": "achievable",
        "current_score": current_score,
        "target_marks": target_clamped,
        "gap": gap,
        "max_achievable_score": max_achievable,
        "message": f"Your goal of {target_clamped} marks is within reach — we found {len(scenarios)} personalised path(s).",
        "scenarios": scenarios,
    }
