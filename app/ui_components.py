"""Styled UI cards, custom CSS, and interactive Altair visualizations."""

from __future__ import annotations

import html
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st


def inject_custom_css() -> None:
    """Inject modern card, typography, badge, and layout styles."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-card {
            background: linear-gradient(135deg, #312E81 0%, #4F46E5 55%, #0EA5E9 100%);
            color: #FFFFFF;
            padding: 1.6rem 1.8rem;
            border-radius: 18px;
            box-shadow: 0 12px 30px rgba(49, 46, 129, 0.18);
            margin-bottom: 1.25rem;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0 0 0.35rem 0;
        }
        .hero-sub {
            font-size: 0.98rem;
            opacity: 0.92;
            margin: 0;
        }
        .tier-pill {
            display: inline-block;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.32);
            color: #FFFFFF;
            margin-bottom: 0.65rem;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
        }
        .kpi-foot {
            font-size: 0.8rem;
            color: #475569;
            margin-top: 0.3rem;
        }
        .habit-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left-width: 5px;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        }
        .habit-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.2rem;
        }
        .habit-name {
            font-size: 0.82rem;
            font-weight: 700;
            color: #334155;
        }
        .habit-badge {
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.14rem 0.55rem;
            border-radius: 999px;
            color: #FFFFFF;
        }
        .habit-val {
            font-size: 1.25rem;
            font-weight: 800;
            color: #0F172A;
        }
        .habit-note {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.15rem;
        }
        .scenario-banner {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #4F46E5;
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        }
        .delta-chip {
            display: inline-block;
            background: #EEF2FF;
            color: #3730A3;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 0.22rem 0.6rem;
            border-radius: 8px;
            margin-right: 0.4rem;
            margin-top: 0.35rem;
        }
        .login-feature-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #EEF2FF 0%, #F8FAFC 45%, #FFFFFF 100%);
            border-right: 1px solid #E2E8F0;
        }
        .sidebar-profile-card {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            background: linear-gradient(135deg, #312E81 0%, #4F46E5 100%);
            color: #FFFFFF;
            padding: 0.9rem 1rem;
            border-radius: 14px;
            box-shadow: 0 8px 20px rgba(79, 70, 229, 0.22);
            margin-bottom: 0.85rem;
        }
        .sidebar-avatar {
            width: 42px;
            height: 42px;
            border-radius: 50%;
            background: rgba(255, 255, 255, 0.2);
            border: 1.5px solid rgba(255, 255, 255, 0.45);
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 0.95rem;
            flex-shrink: 0;
        }
        .sidebar-section-title {
            font-size: 0.75rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #4338CA;
            margin: 0.2rem 0 0.45rem 0;
        }
        .sidebar-hint {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: -0.45rem;
            margin-bottom: 0.45rem;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 600;
            padding: 0.55rem 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_banner(
    title: str,
    subtitle: str,
    badge: str | None = None,
) -> None:
    """Render a gradient hero banner with optional readiness tier pill."""
    badge_html = (
        f'<div class="tier-pill">{html.escape(badge)}</div>' if badge else ""
    )
    st.markdown(
        f"""
        <div class="hero-card">
            {badge_html}
            <div class="hero-title">{html.escape(title)}</div>
            <p class="hero-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_profile_card(full_name: str, username: str, saved_at: str | None = None) -> None:
    """Render an avatar identity card at the top of the sidebar."""
    parts = [p for p in full_name.strip().split() if p]
    initials = (
        (parts[0][0] + parts[-1][0]).upper()
        if len(parts) >= 2
        else (parts[0][:2].upper() if parts else "ST")
    )
    sync_line = f"Saved · {saved_at}" if saved_at else "Unsaved session"
    st.markdown(
        f"""
        <div class="sidebar-profile-card">
            <div class="sidebar-avatar">{html.escape(initials)}</div>
            <div style="min-width:0;">
                <div style="font-weight:700; font-size:0.98rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">
                    {html.escape(full_name)}
                </div>
                <div style="font-size:0.78rem; opacity:0.86;">@{html.escape(username)}</div>
                <div style="font-size:0.72rem; opacity:0.76; margin-top:0.1rem;">{html.escape(sync_line)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(cards: list[dict[str, str]]) -> None:
    """Render a row of styled KPI metric cards."""
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        accent = card.get("accent", "#4F46E5")
        col.markdown(
            f"""
            <div class="kpi-card" style="border-top: 4px solid {html.escape(accent)};">
                <div class="kpi-label">{html.escape(card['label'])}</div>
                <div class="kpi-value">{html.escape(card['value'])}</div>
                <div class="kpi-foot">{html.escape(card.get('footnote', ''))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_habit_health_cards(habits: list[dict[str, str]]) -> None:
    """Render status cards for Study Load, Attendance, and Nightly Sleep."""
    cols = st.columns(len(habits))
    for col, item in zip(cols, habits):
        color = item["color"]
        col.markdown(
            f"""
            <div class="habit-card" style="border-left-color: {html.escape(color)};">
                <div class="habit-top">
                    <span class="habit-name">{html.escape(item['habit'])}</span>
                    <span class="habit-badge" style="background:{html.escape(color)};">{html.escape(item['status'])}</span>
                </div>
                <div class="habit-val">{html.escape(item['value'])}</div>
                <div class="habit-note">{html.escape(item['note'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def build_score_gauge_chart(
    current_score: float,
    target_marks: float,
    max_achievable: float,
) -> alt.Chart:
    """Create a horizontal layered bullet chart for score vs target vs ceiling."""
    df = pd.DataFrame(
        [
            {"Metric": "Current Prediction", "Score": current_score, "Order": 1, "Color": "#0EA5E9"},
            {"Metric": "Realistic Ceiling", "Score": max_achievable, "Order": 2, "Color": "#10B981"},
            {"Metric": "Target Goal", "Score": target_marks, "Order": 3, "Color": "#4F46E5"},
        ]
    )
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=8, size=22)
        .encode(
            x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 100]), title="Exam Score (0–100)"),
            y=alt.Y("Metric:N", sort=alt.SortField("Order"), title=None),
            color=alt.Color("Color:N", scale=None),
            tooltip=[
                alt.Tooltip("Metric:N", title="Benchmark"),
                alt.Tooltip("Score:Q", format=".1f", title="Score"),
            ],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=6, fontWeight="bold", color="#0F172A")
        .encode(
            x="Score:Q",
            y=alt.Y("Metric:N", sort=alt.SortField("Order")),
            text=alt.Text("Score:Q", format=".1f"),
        )
    )
    return (bars + labels).properties(height=150).configure_view(strokeWidth=0)


def build_scenarios_chart(
    current_score: float,
    target_marks: float,
    scenarios: list[dict[str, Any]],
) -> alt.Chart:
    """Compare baseline vs recommended scenarios against the target score line."""
    rows = [{"Plan": "Current Baseline", "Score": current_score, "Kind": "Baseline"}]
    for sc in scenarios:
        rows.append({"Plan": sc["scenario"], "Score": sc["predicted_score"], "Kind": "Scenario"})
    df = pd.DataFrame(rows)

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=42)
        .encode(
            x=alt.X("Plan:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 100]), title="Predicted Marks"),
            color=alt.Color(
                "Kind:N",
                scale=alt.Scale(domain=["Baseline", "Scenario"], range=["#94A3B8", "#4F46E5"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Plan:N", title="Plan"),
                alt.Tooltip("Score:Q", format=".2f", title="Projected Marks"),
            ],
        )
    )
    target_rule = (
        alt.Chart(pd.DataFrame({"Target": [target_marks]}))
        .mark_rule(color="#10B981", strokeDash=[6, 4], strokeWidth=2.5)
        .encode(y="Target:Q")
    )
    return (bars + target_rule).properties(height=250).configure_view(strokeWidth=0)


def build_whatif_chart(
    baseline: float,
    simulated: float,
    target_marks: float,
) -> alt.Chart:
    """Plot current vs simulated vs target exam marks."""
    df = pd.DataFrame(
        [
            {"Stage": "Current Prediction", "Score": baseline, "Color": "#64748B"},
            {"Stage": "What-If Simulation", "Score": simulated, "Color": "#4F46E5"},
            {"Stage": "Target Marks", "Score": target_marks, "Color": "#10B981"},
        ]
    )
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=54)
        .encode(
            x=alt.X("Stage:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 100]), title="Marks"),
            color=alt.Color("Color:N", scale=None),
            tooltip=[
                alt.Tooltip("Stage:N", title="Stage"),
                alt.Tooltip("Score:Q", format=".2f", title="Marks"),
            ],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(dy=-8, fontWeight="bold", color="#0F172A")
        .encode(x=alt.X("Stage:N", sort=None), y="Score:Q", text=alt.Text("Score:Q", format=".1f"))
    )
    return (bars + labels).properties(height=270).configure_view(strokeWidth=0)


def build_progress_chart(history: list[dict[str, Any]]) -> alt.Chart:
    """Render student's check-in progression over time with target overlay."""
    ordered = list(reversed(history))
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(ordered, start=1):
        label = f"#{idx} · {item['logged_at']}"
        rows.append({"Check-In": label, "Order": idx, "Series": "Projected Marks", "Marks": item["predicted_score"]})
        rows.append({"Check-In": label, "Order": idx, "Series": "Target Marks", "Marks": item["target_marks"]})

    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=3)
        .encode(
            x=alt.X("Check-In:N", sort=alt.SortField("Order"), title=None),
            y=alt.Y("Marks:Q", scale=alt.Scale(zero=False), title="Exam Marks"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=["Projected Marks", "Target Marks"],
                    range=["#4F46E5", "#10B981"],
                ),
            ),
            tooltip=["Check-In:N", "Series:N", alt.Tooltip("Marks:Q", format=".2f")],
        )
        .properties(height=270)
        .configure_view(strokeWidth=0)
    )


def build_actual_vs_pred_chart(model_report: dict[str, Any], label: str) -> alt.Chart:
    """Scatter plot of test-set actual vs predicted exam scores."""
    actual = model_report.get("test_actual_sample", [])
    pred = model_report.get("test_pred_sample", [])
    df = pd.DataFrame({"Actual": actual, "Predicted": pred})
    low = float(min(df["Actual"].min(), df["Predicted"].min(), 50))
    high = float(max(df["Actual"].max(), df["Predicted"].max(), 85))
    diag = pd.DataFrame({"Actual": [low, high], "Predicted": [low, high]})

    points = (
        alt.Chart(df)
        .mark_circle(size=55, opacity=0.72, color="#4F46E5")
        .encode(
            x=alt.X("Actual:Q", scale=alt.Scale(domain=[low, high]), title="Actual Exam Score"),
            y=alt.Y("Predicted:Q", scale=alt.Scale(domain=[low, high]), title=f"{label} Prediction"),
            tooltip=[
                alt.Tooltip("Actual:Q", format=".1f"),
                alt.Tooltip("Predicted:Q", format=".2f"),
            ],
        )
    )
    ideal = (
        alt.Chart(diag)
        .mark_line(strokeDash=[5, 4], color="#10B981", strokeWidth=2)
        .encode(x="Actual:Q", y="Predicted:Q")
    )
    return (points + ideal).properties(height=280).configure_view(strokeWidth=0)


def build_feature_impact_chart(values: dict[str, float], value_title: str, color: str) -> alt.Chart:
    """Horizontal bar chart for linear marginal effects or RF feature importances."""
    df = pd.DataFrame(
        [{"Feature": k.replace("_", " "), "Value": float(v)} for k, v in values.items()]
    )
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=6, size=26, color=color)
        .encode(
            x=alt.X("Value:Q", title=value_title),
            y=alt.Y("Feature:N", sort="-x", title=None),
            tooltip=["Feature:N", alt.Tooltip("Value:Q", format=".4f")],
        )
    )
    return bars.properties(height=210).configure_view(strokeWidth=0)
