"""Custom CSS styling for a calm, clinical, trustworthy Streamlit interface."""

from __future__ import annotations

CUSTOM_CSS = """
<style>
    /* Global layout polish */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Hero header card */
    .hp-hero {
        background: linear-gradient(135deg, #0F766E 0%, #115E59 55%, #0F172A 100%);
        color: #FFFFFF;
        padding: 2rem 2.2rem;
        border-radius: 18px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.12);
    }
    .hp-hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #CCFBF1;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.75rem;
    }
    .hp-hero h1 {
        color: #FFFFFF !important;
        font-size: 2.15rem !important;
        font-weight: 800 !important;
        margin: 0 0 0.45rem 0 !important;
        line-height: 1.2 !important;
    }
    .hp-hero p {
        color: #E2E8F0;
        font-size: 1.02rem;
        margin: 0;
        max-width: 780px;
        line-height: 1.55;
    }

    /* Generic card */
    .hp-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .hp-card-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.35rem;
    }
    .hp-card-text {
        font-size: 0.92rem;
        color: #475569;
        line-height: 1.5;
        margin-bottom: 0.65rem;
    }
    .hp-chip {
        display: inline-block;
        background: #F1F5F9;
        color: #334155;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        margin-right: 0.35rem;
        margin-top: 0.2rem;
    }

    /* Risk result summary badge */
    .hp-risk-pill {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.88rem;
        letter-spacing: 0.03em;
    }

    /* Disclaimer banner */
    .hp-disclaimer {
        background: #F0F9FF;
        border: 1px solid #BAE6FD;
        border-left: 4px solid #0284C7;
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        color: #0C4A6E;
        font-size: 0.88rem;
        line-height: 1.48;
        margin: 0.85rem 0;
    }
    .hp-warning {
        background: #FFF7ED;
        border: 1px solid #FED7AA;
        border-left: 4px solid #EA580C;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        color: #7C2D12;
        font-size: 0.86rem;
        line-height: 1.45;
        margin: 0.65rem 0;
    }

    /* Recommendation cards */
    .hp-rec {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0F766E;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .hp-rec-high { border-left-color: #BE123C; }
    .hp-rec-moderate { border-left-color: #D97706; }
    .hp-rec-cat {
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.15rem;
    }
    .hp-rec-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .hp-rec-detail {
        font-size: 0.88rem;
        color: #475569;
        line-height: 1.48;
    }

    /* Metric strip */
    .hp-kpi {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        text-align: center;
    }
    .hp-kpi-val {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F766E;
        line-height: 1.2;
    }
    .hp-kpi-lbl {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-top: 0.2rem;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .hp-sidebar-brand {
        font-size: 1.25rem;
        font-weight: 800;
        color: #0F766E;
        margin-bottom: 0.1rem;
    }
    .hp-sidebar-sub {
        font-size: 0.8rem;
        color: #64748B;
        margin-bottom: 1rem;
    }
</style>
"""
