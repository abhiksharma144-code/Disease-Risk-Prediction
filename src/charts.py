"""Clinical, high-contrast Plotly chart builders for HealthPredict."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from src.schemas import FEATURE_LABELS


def build_risk_gauge(
    probability_pct: float,
    risk_tier: str,
    threshold_pct: float,
    risk_bands: dict[str, float],
) -> go.Figure:
    """Render a clean semicircle risk gauge with low/moderate/high bands."""
    low_max = float(risk_bands.get("low_max", 0.33)) * 100.0
    high_min = float(risk_bands.get("high_min", 0.62)) * 100.0

    bar_color = {"Low": "#0F766E", "Moderate": "#D97706", "High": "#BE123C"}.get(risk_tier, "#0F766E")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability_pct,
            number={"suffix": "%", "font": {"size": 44, "color": "#0F172A", "family": "Inter, sans-serif"}},
            title={
                "text": f"<b>{risk_tier.upper()} RISK TIER</b>",
                "font": {"size": 14, "color": bar_color, "family": "Inter, sans-serif"},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8", "dtick": 20},
                "bar": {"color": bar_color, "thickness": 0.30},
                "bgcolor": "#F1F5F9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, low_max], "color": "#CCFBF1"},
                    {"range": [low_max, high_min], "color": "#FEF3C7"},
                    {"range": [high_min, 100], "color": "#FFE4E6"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.80,
                    "value": threshold_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=275,
        margin=dict(l=22, r=22, t=42, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif"},
    )
    return fig


def build_factor_chart(contributions: list[dict[str, Any]], top_n: int = 8) -> go.Figure:
    """Horizontal diverging bar chart showing local feature contributions in percentage points."""
    subset = [c for c in contributions[:top_n]]
    subset.reverse()  # Highest impact on top

    labels = [f"{c['label']}<br><span style='color:#64748B;font-size:11px'>Value: {c['user_value']}</span>" for c in subset]
    values = [c["impact_pp"] for c in subset]
    colors = ["#BE123C" if v > 0 else "#0F766E" for v in values]
    text = [f"{v:+.1f} pp" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0), cornerradius=4),
            text=text,
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Impact vs. baseline: %{x:+.2f} percentage points<br>"
                "<extra></extra>"
            ),
        )
    )
    max_abs = max((abs(v) for v in values), default=5.0)
    pad = max(3.5, max_abs * 0.28)
    fig.update_layout(
        height=max(290, len(subset) * 44 + 55),
        margin=dict(l=10, r=42, t=28, b=36),
        xaxis=dict(
            title="Estimated Risk Shift vs. Baseline (percentage points)",
            range=[-max_abs - pad, max_abs + pad],
            zeroline=True,
            zerolinewidth=1.5,
            zerolinecolor="#475569",
            gridcolor="#E2E8F0",
            tickfont=dict(size=11, color="#475569"),
        ),
        yaxis=dict(tickfont=dict(size=12, color="#0F172A"), automargin=True),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def build_global_importance_chart(importances: list[dict[str, Any]], top_n: int = 10) -> go.Figure:
    subset = list(importances[:top_n])[::-1]
    labels = [FEATURE_LABELS.get(item["feature"], item["feature"]) for item in subset]
    values = [round(item["importance"] * 100.0, 1) for item in subset]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color="#0F766E", cornerradius=4),
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        height=max(280, len(subset) * 34 + 45),
        margin=dict(l=10, r=40, t=20, b=35),
        xaxis=dict(title="Relative Importance (%)", gridcolor="#E2E8F0", range=[0, max(values, default=20) * 1.25]),
        yaxis=dict(automargin=True, tickfont=dict(size=12, color="#0F172A")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_roc_comparison_chart(models_meta: dict[str, Any], selected_model: str) -> go.Figure:
    palette = {
        "Logistic Regression": "#0F766E",
        "Random Forest": "#1D4ED8",
        "Gradient Boosting": "#D97706",
    }
    fig = go.Figure()
    for name, info in models_meta.items():
        roc = info["roc_curve"]
        auc = info["test"]["roc_auc"]
        is_best = name == selected_model
        fig.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"{name} (AUC {auc:.3f}){' ★' if is_best else ''}",
                line=dict(color=palette.get(name, "#475569"), width=3 if is_best else 2, dash="solid" if is_best else "dot"),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC 0.500)",
            line=dict(color="#94A3B8", width=1.5, dash="dash"),
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        height=340,
        margin=dict(l=18, r=18, t=28, b=36),
        xaxis=dict(title="False Positive Rate (1 - Specificity)", range=[0, 1], gridcolor="#E2E8F0"),
        yaxis=dict(title="True Positive Rate (Recall / Sensitivity)", range=[0, 1.02], gridcolor="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_confusion_matrix_chart(cm: list[list[int]]) -> go.Figure:
    z = cm[::-1]
    y_labels = ["Actual Positive", "Actual Negative"]
    x_labels = ["Predicted Negative", "Predicted Positive"]
    text = [[str(val) for val in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            text=text,
            texttemplate="<b>%{text}</b>",
            textfont={"size": 18, "color": "#0F172A"},
            colorscale=[[0, "#F1F5F9"], [0.5, "#99F6E4"], [1.0, "#0F766E"]],
            showscale=False,
        )
    )
    fig.update_layout(
        height=260,
        margin=dict(l=18, r=18, t=18, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_history_trend_chart(history: list[dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    color_map = {"diabetes": "#0F766E", "heart": "#BE123C", "stroke": "#1D4ED8"}
    by_disease: dict[str, list[tuple[int, float, str]]] = {}
    for idx, entry in enumerate(history, start=1):
        did = entry["disease_id"]
        by_disease.setdefault(did, []).append((idx, entry["probability_pct"], entry["risk_tier"]))

    for did, pts in by_disease.items():
        name = next(e["disease_name"] for e in history if e["disease_id"] == did)
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in pts],
                y=[p[1] for p in pts],
                mode="lines+markers",
                name=name,
                line=dict(color=color_map.get(did, "#0F766E"), width=2.5),
                marker=dict(size=9),
                customdata=[p[2] for p in pts],
                hovertemplate="Run #%{x}<br>Risk Score: %{y:.1f}% (%{customdata})<extra></extra>",
            )
        )

    fig.update_layout(
        height=290,
        margin=dict(l=16, r=16, t=24, b=36),
        xaxis=dict(title="Assessment # (this session)", dtick=1, gridcolor="#E2E8F0"),
        yaxis=dict(title="Predicted Risk Score (%)", range=[0, 100], gridcolor="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
