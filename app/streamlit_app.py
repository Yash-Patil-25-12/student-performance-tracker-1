"""Streamlit UI for the AI-Based Personalised Student Improvement Planner."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_components import (
    build_actual_vs_pred_chart,
    build_feature_impact_chart,
    build_progress_chart,
    build_scenarios_chart,
    build_score_gauge_chart,
    build_whatif_chart,
    inject_custom_css,
    render_habit_health_cards,
    render_hero_banner,
    render_kpi_cards,
    render_sidebar_profile_card,
)
from src.auth import (
    StudentAccount,
    authenticate_student,
    delete_progress_snapshot,
    ensure_demo_student,
    get_progress_history,
    load_student_profile,
    log_progress_snapshot,
    register_student,
    save_student_profile,
)
from src.config import MODELS_DIR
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

st.set_page_config(
    page_title="AI Student Improvement Planner",
    page_icon="🎓",
    layout="wide",
)

DEFAULT_PROFILE = {
    "hours_studied": 16,
    "attendance": 75,
    "previous_scores": 68,
    "sleep_hours": 6.5,
    "target_marks": 80,
}


@st.cache_resource
def load_models() -> dict[str, object]:
    return {
        "Multiple Linear Regression": joblib.load(MODELS_DIR / "linear_regression.joblib"),
        "Random Forest Regressor": joblib.load(MODELS_DIR / "random_forest.joblib"),
    }


@st.cache_data
def load_report() -> dict[str, Any]:
    return json.loads((MODELS_DIR / "metrics_report.json").read_text(encoding="utf-8"))


def ensure_models_ready() -> bool:
    required = [
        MODELS_DIR / "linear_regression.joblib",
        MODELS_DIR / "random_forest.joblib",
        MODELS_DIR / "metrics_report.json",
    ]
    if all(p.exists() for p in required):
        return True

    st.warning("Trained models were not found yet in `models/`.")
    if st.button("Train Models Now"):
        with st.spinner("Training Multiple Linear Regression and Random Forest Regressor..."):
            train_and_compare()
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()
    return False


STUDENT_PERSONAS: dict[str, dict[str, float]] = {
    "At-Risk": {
        "hours_studied": 9,
        "attendance": 64,
        "previous_scores": 56,
        "sleep_hours": 5.5,
        "target_marks": 72,
    },
    "Steady": {
        "hours_studied": 18,
        "attendance": 80,
        "previous_scores": 70,
        "sleep_hours": 7.0,
        "target_marks": 80,
    },
    "High Flyer": {
        "hours_studied": 30,
        "attendance": 94,
        "previous_scores": 86,
        "sleep_hours": 8.0,
        "target_marks": 90,
    },
}


def _apply_profile_values(values: dict[str, Any]) -> None:
    st.session_state["profile_hours_studied"] = int(round(values["hours_studied"]))
    st.session_state["profile_attendance"] = int(round(values["attendance"]))
    st.session_state["profile_previous_scores"] = int(round(values["previous_scores"]))
    st.session_state["profile_sleep_hours"] = float(values["sleep_hours"])
    st.session_state["profile_target_marks"] = int(round(values["target_marks"]))


def _load_account_into_session(account: StudentAccount) -> None:
    """Hydrate session state with the student's saved study profile."""
    st.session_state["student_account"] = account
    saved = load_student_profile(account.id)
    st.session_state["profile_saved_at"] = saved["updated_at"] if saved else None
    _apply_profile_values(saved or DEFAULT_PROFILE)


def _sign_out() -> None:
    for key in list(st.session_state.keys()):
        if key == "student_account" or key.startswith("profile_") or key.startswith("whatif_"):
            del st.session_state[key]
    st.rerun()


def render_auth_screen(report: dict[str, Any]) -> None:
    """Render an inviting student sign-in and registration portal."""
    total_records = report.get("cleaning_report", {}).get("final_rows", 6586)
    best_model = report.get("best_model_by_val_rmse", "Multiple Linear Regression")

    render_hero_banner(
        title="AI-Based Personalised Student Improvement Planner",
        subtitle=(
            f"Powered by {total_records:,} real student records and {best_model}. "
            "Sign in to discover realistic paths to your target exam score."
        ),
        badge="SMART ACADEMIC COACH",
    )

    left_col, right_col = st.columns([1.25, 1.0], gap="large")

    with left_col:
        tab_signin, tab_register = st.tabs(["Sign In", "Create Student Account"])

        with tab_signin:
            with st.form("student_signin_form"):
                username = st.text_input("Username", placeholder="e.g. alex_demo")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

            if submitted:
                ok, message, account = authenticate_student(username, password)
                if ok and account is not None:
                    _load_account_into_session(account)
                    st.rerun()
                else:
                    st.error(message)

        with tab_register:
            with st.form("student_register_form"):
                reg_name = st.text_input("Full Name", placeholder="e.g. Priya Sharma")
                reg_username = st.text_input("Choose a Username", placeholder="e.g. priya_s")
                reg_email = st.text_input("Student Email (optional)", placeholder="priya@college.edu")
                reg_password = st.text_input("Password (6+ characters)", type="password")
                reg_confirm = st.text_input("Confirm Password", type="password")
                reg_submit = st.form_submit_button("Create Account", type="primary", width="stretch")

            if reg_submit:
                if reg_password != reg_confirm:
                    st.error("Passwords do not match. Please try again.")
                else:
                    ok, message, account = register_student(
                        username=reg_username,
                        full_name=reg_name,
                        password=reg_password,
                        email=reg_email,
                    )
                    if ok and account is not None:
                        _load_account_into_session(account)
                        st.success(message)
                        st.rerun()
                    else:
                        st.error(message)

    with right_col:
        st.markdown(
            """
            <div class="login-feature-card">
                <h4 style="margin:0 0 0.35rem 0;">Quick Demo Access</h4>
                <p style="margin:0 0 0.5rem 0; color:#475569; font-size:0.9rem;">
                    Jump straight into a pre-configured student workspace for <strong>Alex Rivera</strong>
                    (<code>alex_demo</code> / <code>student123</code>).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Continue as Demo Student", type="primary", width="stretch"):
            demo_account = ensure_demo_student()
            _load_account_into_session(demo_account)
            st.rerun()

        st.markdown(
            """
            <div class="login-feature-card" style="margin-top:0.85rem;">
                <h4 style="margin:0 0 0.45rem 0;">Why students use this planner</h4>
                <ul style="margin:0; padding-left:1.15rem; color:#334155; font-size:0.9rem; line-height:1.6;">
                    <li><strong>Realistic Goal Paths:</strong> Balances study hours, attendance, and healthy sleep.</li>
                    <li><strong>7-Day Study Routine:</strong> Turns target hours into a daily focus schedule.</li>
                    <li><strong>Progress Timeline:</strong> Saves weekly check-ins and exports checklists.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_planner_tab(
    account: StudentAccount,
    model: Any,
    profile: StudentProfile,
    target_marks: float,
) -> None:
    """Render target readiness, charts, scenario cards, and 7-day study routine."""
    plan = recommend_improvement_scenarios(model, profile, target_marks)

    gap_color = "#059669" if plan["gap"] <= 0 else "#4F46E5" if plan["gap"] <= 10 else "#D97706"
    render_kpi_cards(
        [
            {
                "label": "Predicted Marks",
                "value": f"{plan['current_score']:.1f}",
                "footnote": "Based on current habits",
                "accent": "#0EA5E9",
            },
            {
                "label": "Target Marks",
                "value": f"{plan['target_marks']:.1f}",
                "footnote": "Your exam goal",
                "accent": "#4F46E5",
            },
            {
                "label": "Gap to Target",
                "value": f"{plan['gap']:+.1f}",
                "footnote": "On track!" if plan["gap"] <= 0 else "Points to gain",
                "accent": gap_color,
            },
            {
                "label": "Realistic Ceiling",
                "value": f"{plan['max_achievable_score']:.1f}",
                "footnote": "Max within healthy limits",
                "accent": "#10B981",
            },
        ]
    )

    st.write("")
    if plan["status"] == "target_met":
        st.success(plan["message"])
    elif plan["status"] == "partially_achievable":
        st.warning(plan["message"])
    else:
        st.info(plan["message"])

    if not plan["scenarios"]:
        st.altair_chart(
            build_score_gauge_chart(
                plan["current_score"], plan["target_marks"], plan["max_achievable_score"]
            ),
            width="stretch",
        )
        if st.button("Log Current Routine to Progress", key="log_met_baseline"):
            log_progress_snapshot(
                student_id=account.id,
                scenario_name="Target Already Met",
                hours_studied=profile.hours_studied,
                attendance=profile.attendance,
                previous_scores=profile.previous_scores,
                sleep_hours=profile.sleep_hours,
                predicted_score=plan["current_score"],
                target_marks=target_marks,
                note="Goal already met with current routine.",
            )
            st.success("Snapshot saved to My Progress & Plans.")
        return

    chart_left, chart_right = st.columns([1.0, 1.15], gap="large")
    with chart_left:
        st.markdown("#### Score Readiness Gauge")
        st.altair_chart(
            build_score_gauge_chart(
                plan["current_score"], plan["target_marks"], plan["max_achievable_score"]
            ),
            width="stretch",
        )
    with chart_right:
        st.markdown("#### Pathway Comparison vs. Target (Dashed Line)")
        st.altair_chart(
            build_scenarios_chart(plan["current_score"], plan["target_marks"], plan["scenarios"]),
            width="stretch",
        )

    st.markdown("#### Personalised Improvement Pathways")
    card_cols = st.columns(len(plan["scenarios"]))
    for col, sc in zip(card_cols, plan["scenarios"]):
        with col:
            st.markdown(
                f"""
                <div class="scenario-banner">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <strong style="font-size:1.05rem; color:#0F172A;">{html.escape(sc['scenario'])}</strong>
                        <span style="background:#EEF2FF; color:#4F46E5; font-weight:800; padding:0.2rem 0.6rem; border-radius:999px; font-size:0.85rem;">
                            {sc['predicted_score']:.1f} / 100
                        </span>
                    </div>
                    <p style="color:#475569; font-size:0.86rem; margin:0.45rem 0 0.5rem 0;">
                        {html.escape(sc['strategy'])}
                    </p>
                    <div>
                        <span class="delta-chip">Study: {sc['hours_studied']}h ({sc['delta_hours_studied']:+.1f})</span>
                        <span class="delta-chip">Attend: {sc['attendance']:.0f}% ({sc['delta_attendance']:+.0f}%)</span>
                        <span class="delta-chip">Sleep: {sc['sleep_hours']}h ({sc['delta_sleep_hours']:+.1f})</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Interactive Weekly Action Plan & 7-Day Schedule")
    scenario_names = [s["scenario"] for s in plan["scenarios"]]
    chosen_name = st.selectbox("Select a pathway to activate", scenario_names)
    chosen = next(s for s in plan["scenarios"] if s["scenario"] == chosen_name)

    action_col, schedule_col = st.columns([1.0, 1.15], gap="large")
    with action_col:
        st.markdown("**Habit Checklist**")
        for idx, tip in enumerate(chosen["coaching_tips"]):
            st.checkbox(tip, key=f"tip_check_{chosen['scenario']}_{idx}")

        plan_note = st.text_input(
            "Reflection or week goal note",
            placeholder="e.g. Starting Monday evening focus blocks",
            key="planner_note_input",
        )
        btn_save, btn_dl = st.columns(2)
        if btn_save.button("Save Plan Snapshot", type="primary", width="stretch"):
            log_progress_snapshot(
                student_id=account.id,
                scenario_name=chosen["scenario"],
                hours_studied=chosen["hours_studied"],
                attendance=chosen["attendance"],
                previous_scores=profile.previous_scores,
                sleep_hours=chosen["sleep_hours"],
                predicted_score=chosen["predicted_score"],
                target_marks=target_marks,
                note=plan_note,
            )
            st.success(f"Saved '{chosen['scenario']}' to My Progress & Plans.")

        checklist_md = format_plan_markdown(account.full_name, chosen, target_marks)
        btn_dl.download_button(
            label="Download Plan (.md)",
            data=checklist_md,
            file_name=f"{account.username}_study_plan.md",
            mime="text/markdown",
            width="stretch",
        )

    with schedule_col:
        st.markdown("**Suggested 7-Day Study & Sleep Routine**")
        schedule_df = pd.DataFrame(
            build_weekly_schedule(chosen["hours_studied"], chosen["sleep_hours"])
        )
        st.dataframe(schedule_df, width="stretch", hide_index=True)


def render_whatif_tab(
    account: StudentAccount,
    model: Any,
    profile: StudentProfile,
    target_marks: float,
) -> None:
    """Render interactive what-if simulation with one-click habit boosters."""
    st.subheader("Interactive What-If Lab")
    st.caption("Test quick habit boosters or fine-tune the sliders to preview score changes live.")

    st.session_state.setdefault("whatif_d_study", 4)
    st.session_state.setdefault("whatif_d_att", 5)
    st.session_state.setdefault("whatif_d_sleep", 0.5)

    p1, p2, p3, p4 = st.columns(4)
    if p1.button("Balanced Boost (+4h, +8%, +0.5h)", width="stretch"):
        st.session_state["whatif_d_study"] = 4
        st.session_state["whatif_d_att"] = 8
        st.session_state["whatif_d_sleep"] = 0.5
    if p2.button("Exam Sprint (+10h study)", width="stretch"):
        st.session_state["whatif_d_study"] = 10
        st.session_state["whatif_d_att"] = 0
        st.session_state["whatif_d_sleep"] = 0.0
    if p3.button("Attendance Focus (+15% att)", width="stretch"):
        st.session_state["whatif_d_study"] = 2
        st.session_state["whatif_d_att"] = 15
        st.session_state["whatif_d_sleep"] = 0.5
    if p4.button("Sleep Recovery (+1.5h sleep)", width="stretch"):
        st.session_state["whatif_d_study"] = 0
        st.session_state["whatif_d_att"] = 5
        st.session_state["whatif_d_sleep"] = 1.5

    col_a, col_b, col_c = st.columns(3)
    d_study = col_a.slider("Change in Study Hours / week", -10, 20, key="whatif_d_study")
    d_att = col_b.slider("Change in Attendance (%)", -20, 30, key="whatif_d_att")
    d_sleep = col_c.slider("Change in Sleep Hours / night", -3.0, 3.0, step=0.5, key="whatif_d_sleep")

    sim = what_if_analysis(model, profile, d_study, d_att, d_sleep)
    render_kpi_cards(
        [
            {
                "label": "Baseline Predicted Marks",
                "value": f"{sim['baseline_score']:.2f}",
                "footnote": "Current habit baseline",
                "accent": "#64748B",
            },
            {
                "label": "Simulated Marks",
                "value": f"{sim['adjusted_score']:.2f}",
                "footnote": f"{sim['score_delta']:+.2f} change from baseline",
                "accent": "#4F46E5",
            },
            {
                "label": "Previous Scores (Fixed)",
                "value": f"{profile.previous_scores:.0f}",
                "footnote": "Historical exam record",
                "accent": "#10B981",
            },
        ]
    )

    st.write("")
    st.altair_chart(
        build_whatif_chart(sim["baseline_score"], sim["adjusted_score"], float(target_marks)),
        width="stretch",
    )

    adj = sim["adjusted_profile"]
    if st.button("Save Simulation as Check-In", type="primary", key="save_whatif_checkin"):
        log_progress_snapshot(
            student_id=account.id,
            scenario_name="What-If Simulation",
            hours_studied=adj["hours_studied"],
            attendance=adj["attendance"],
            previous_scores=adj["previous_scores"],
            sleep_hours=adj["sleep_hours"],
            predicted_score=sim["adjusted_score"],
            target_marks=target_marks,
            note=f"Simulated deltas: {d_study:+.0f}h study, {d_att:+.0f}% att, {d_sleep:+.1f}h sleep",
        )
        st.success("What-If simulation saved to My Progress & Plans.")


def render_progress_tab(account: StudentAccount) -> None:
    """Render saved student check-ins, milestone stats, and progress timeline."""
    st.subheader(f"{account.full_name}'s Progress & Saved Plans")
    history = get_progress_history(account.id)

    if not history:
        st.info(
            "No saved plans or check-ins yet. Click **Save Plan Snapshot** in Improvement Planner "
            "or **Save Simulation as Check-In** in What-If Analysis to start your timeline."
        )
        return

    history_df = pd.DataFrame(history)
    latest_score = float(history_df.iloc[0]["predicted_score"])
    best_score = float(history_df["predicted_score"].max())
    avg_study = float(history_df["hours_studied"].mean())

    render_kpi_cards(
        [
            {
                "label": "Saved Check-Ins",
                "value": str(len(history_df)),
                "footnote": "Snapshots logged",
                "accent": "#4F46E5",
            },
            {
                "label": "Latest Projected",
                "value": f"{latest_score:.1f}",
                "footnote": history_df.iloc[0]["scenario_name"],
                "accent": "#0EA5E9",
            },
            {
                "label": "Best Projected",
                "value": f"{best_score:.1f}",
                "footnote": "Highest saved outlook",
                "accent": "#10B981",
            },
            {
                "label": "Avg Planned Study",
                "value": f"{avg_study:.1f}h",
                "footnote": "Hours per week",
                "accent": "#F59E0B",
            },
        ]
    )

    st.write("")
    st.markdown("#### Projected Score Progression")
    st.altair_chart(build_progress_chart(history), width="stretch")

    display_df = history_df[
        [
            "id",
            "logged_at",
            "scenario_name",
            "hours_studied",
            "attendance",
            "sleep_hours",
            "predicted_score",
            "target_marks",
            "note",
        ]
    ].rename(
        columns={
            "id": "ID",
            "logged_at": "Saved At",
            "scenario_name": "Plan / Check-In",
            "hours_studied": "Study (hrs/wk)",
            "attendance": "Attendance (%)",
            "sleep_hours": "Sleep (hrs)",
            "predicted_score": "Projected Marks",
            "target_marks": "Target Marks",
            "note": "Note",
        }
    )
    st.dataframe(display_df, width="stretch", hide_index=True)

    with st.expander("Manage saved snapshots"):
        entry_options = {
            f"#{row['id']} — {row['scenario_name']} ({row['logged_at']})": int(row["id"])
            for row in history
        }
        selected_label = st.selectbox("Select entry to remove", list(entry_options.keys()))
        if st.button("Delete Selected Entry"):
            if delete_progress_snapshot(account.id, entry_options[selected_label]):
                st.success("Removed entry from your history.")
                st.rerun()


def render_model_comparison_tab(report: dict[str, Any]) -> None:
    """Render benchmark metrics, scatter diagnostics, and feature impact charts."""
    st.subheader("Multiple Linear Regression vs. Random Forest Regressor")
    lr = report["models"]["linear_regression"]
    rf = report["models"]["random_forest"]
    base = report["baseline_mean"]

    summary_df = pd.DataFrame(
        [
            {
                "Model": "Baseline (Mean)",
                "Val MAE": base["validation"]["mae"],
                "Val RMSE": base["validation"]["rmse"],
                "Val R²": base["validation"]["r2"],
                "Test MAE": base["test"]["mae"],
                "Test RMSE": base["test"]["rmse"],
                "Test R²": base["test"]["r2"],
            },
            {
                "Model": lr["name"],
                "Val MAE": lr["validation"]["mae"],
                "Val RMSE": lr["validation"]["rmse"],
                "Val R²": lr["validation"]["r2"],
                "Test MAE": lr["test"]["mae"],
                "Test RMSE": lr["test"]["rmse"],
                "Test R²": lr["test"]["r2"],
            },
            {
                "Model": rf["name"],
                "Val MAE": rf["validation"]["mae"],
                "Val RMSE": rf["validation"]["rmse"],
                "Val R²": rf["validation"]["r2"],
                "Test MAE": rf["test"]["mae"],
                "Test RMSE": rf["test"]["rmse"],
                "Test R²": rf["test"]["r2"],
            },
        ]
    )
    st.dataframe(summary_df, width="stretch", hide_index=True)

    col_l, col_r = st.columns(2, gap="large")
    with col_l:
        st.markdown("**Linear Regression Marginal Effects (marks per +1 unit)**")
        st.altair_chart(
            build_feature_impact_chart(
                lr["feature_coefficients_per_unit"], "Marks per +1 unit", "#4F46E5"
            ),
            width="stretch",
        )
    with col_r:
        st.markdown("**Random Forest Feature Importances**")
        st.altair_chart(
            build_feature_impact_chart(rf["feature_importances"], "Importance", "#0EA5E9"),
            width="stretch",
        )

    st.markdown("#### Test-Set Diagnostic: Actual vs. Predicted Scores")
    diag_choice = st.radio(
        "Inspect test-set scatter plot for",
        ["Multiple Linear Regression", "Random Forest Regressor"],
        horizontal=True,
    )
    chosen_report = lr if diag_choice == "Multiple Linear Regression" else rf
    st.altair_chart(build_actual_vs_pred_chart(chosen_report, diag_choice), width="stretch")


def render_sidebar(
    account: StudentAccount,
    model_names: list[str],
    best_name: str,
) -> tuple[str, StudentProfile, int]:
    """Render structured, card-grouped student inputs and profile actions."""
    default_idx = model_names.index(best_name) if best_name in model_names else 0

    with st.sidebar:
        render_sidebar_profile_card(
            full_name=account.full_name,
            username=account.username,
            saved_at=st.session_state.get("profile_saved_at"),
        )

        for field, default_val in DEFAULT_PROFILE.items():
            st.session_state.setdefault(f"profile_{field}", default_val)

        with st.expander("Quick Load Profile Preset", expanded=False):
            p_col1, p_col2 = st.columns(2)
            if p_col1.button("At-Risk", width="stretch", key="persona_at_risk"):
                _apply_profile_values(STUDENT_PERSONAS["At-Risk"])
            if p_col2.button("Steady", width="stretch", key="persona_steady"):
                _apply_profile_values(STUDENT_PERSONAS["Steady"])
            p_col3, p_col4 = st.columns(2)
            if p_col3.button("High Flyer", width="stretch", key="persona_high_flyer"):
                _apply_profile_values(STUDENT_PERSONAS["High Flyer"])
            if p_col4.button("My Saved", width="stretch", key="persona_saved"):
                saved = load_student_profile(account.id)
                _apply_profile_values(saved or DEFAULT_PROFILE)

        with st.container(border=True):
            st.markdown('<div class="sidebar-section-title">1 · Actionable Weekly Habits</div>', unsafe_allow_html=True)
            hours_studied = st.slider("Study Hours (per week)", 1, 45, key="profile_hours_studied")
            st.markdown(
                f'<div class="sidebar-hint">≈ {hours_studied / 7:.1f} hrs/day across a 7-day week</div>',
                unsafe_allow_html=True,
            )

            attendance = st.slider("Class Attendance (%)", 50, 100, key="profile_attendance")
            attended_of_20 = int(round(attendance / 5))
            st.markdown(
                f'<div class="sidebar-hint">Roughly {attended_of_20} of every 20 classes attended</div>',
                unsafe_allow_html=True,
            )

            sleep_hours = st.slider(
                "Nightly Sleep (hours)",
                4.0,
                11.0,
                step=0.5,
                key="profile_sleep_hours",
            )
            sleep_note = (
                "Healthy 7–9 hr recovery window"
                if 7.0 <= sleep_hours <= 9.0
                else "Below optimal rest — aim for 7–8.5 hrs"
                if sleep_hours < 7.0
                else "Above typical 7–9 hr window"
            )
            st.markdown(f'<div class="sidebar-hint">{sleep_note}</div>', unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown('<div class="sidebar-section-title">2 · Baseline & Exam Goal</div>', unsafe_allow_html=True)
            previous_scores = st.slider("Previous Exam Score", 30, 100, key="profile_previous_scores")
            st.markdown(
                '<div class="sidebar-hint">Fixed history (kept constant in plans)</div>',
                unsafe_allow_html=True,
            )
            target_marks = st.slider("Target Exam Marks", 40, 100, key="profile_target_marks")

        with st.container(border=True):
            st.markdown('<div class="sidebar-section-title">3 · AI Forecast Engine</div>', unsafe_allow_html=True)
            selected_model_name = st.radio(
                "Prediction Model",
                model_names,
                index=default_idx,
                format_func=lambda m: f"{m} (Best)" if m == best_name else m,
                label_visibility="collapsed",
            )

        btn_save, btn_out = st.columns(2)
        if btn_save.button("Save Profile", type="primary", width="stretch"):
            save_student_profile(
                student_id=account.id,
                hours_studied=hours_studied,
                attendance=attendance,
                previous_scores=previous_scores,
                sleep_hours=sleep_hours,
                target_marks=target_marks,
            )
            saved_row = load_student_profile(account.id)
            st.session_state["profile_saved_at"] = saved_row["updated_at"] if saved_row else None
            st.success("Profile saved!")

        if btn_out.button("Sign Out", width="stretch"):
            _sign_out()

    profile = StudentProfile(
        hours_studied=hours_studied,
        attendance=attendance,
        previous_scores=previous_scores,
        sleep_hours=sleep_hours,
    )
    return selected_model_name, profile, int(target_marks)


def main() -> None:
    inject_custom_css()

    if not ensure_models_ready():
        return

    report = load_report()
    account: StudentAccount | None = st.session_state.get("student_account")
    if account is None:
        render_auth_screen(report)
        return

    models = load_models()

    if report.get("is_demo_dataset"):
        st.info(
            "Currently running on a **synthetic demo dataset**. To train on the official Kaggle "
            "dataset, place `StudentPerformanceFactors.csv` in `data/raw/` and run "
            "`python -m src.train --strict-real`."
        )

    best_name = report.get("best_model_by_val_rmse", "Multiple Linear Regression")
    model_names = list(models.keys())
    selected_model_name, profile, target_marks = render_sidebar(account, model_names, best_name)
    model = models[selected_model_name]
    current_score = predict_score(model, profile)
    tier_label, _, tier_note = get_readiness_tier(current_score)

    render_hero_banner(
        title=f"Welcome back, {account.full_name}",
        subtitle=f"{tier_note} · Active model: {selected_model_name}",
        badge=f"{tier_label} · Projected {current_score:.1f}/100",
    )

    render_habit_health_cards(get_habit_health(profile))
    st.write("")

    tab_planner, tab_whatif, tab_progress, tab_compare = st.tabs(
        ["Improvement Planner", "What-If Analysis", "My Progress & Plans", "Model Comparison"]
    )

    with tab_planner:
        render_planner_tab(account, model, profile, target_marks)
    with tab_whatif:
        render_whatif_tab(account, model, profile, target_marks)
    with tab_progress:
        render_progress_tab(account)
    with tab_compare:
        render_model_comparison_tab(report)


if __name__ == "__main__":
    main()
