"""HealthPredict — Multi-Disease Risk Prediction & Explainability Web App."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from src.charts import (
    build_confusion_matrix_chart,
    build_factor_chart,
    build_global_importance_chart,
    build_history_trend_chart,
    build_risk_gauge,
    build_roc_comparison_chart,
)
from src.predictor import (
    format_report_text,
    load_all_metadata,
    load_model_bundle,
    predict_disease_risk,
)
from src.recommendations import MEDICAL_DISCLAIMER
from src.sample_profiles import SAMPLE_PROFILES
from src.schemas import (
    CATEGORICAL_OPTIONS,
    DISEASE_INFO,
    DISEASE_ORDER,
    FEATURE_HELP,
    FEATURE_LABELS,
)
from src.ui_styles import CUSTOM_CSS

st.set_page_config(
    page_title="HealthPredict — Disease Risk Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached resource wrappers for Streamlit
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading screening models...")
def get_metadata() -> dict[str, Any]:
    return load_all_metadata()


@st.cache_resource(show_spinner=False)
def warm_models() -> dict[str, Any]:
    return {did: load_model_bundle(did) for did in DISEASE_ORDER}


def _init_session_state() -> None:
    if "page" not in st.session_state:
        st.session_state["page"] = "Overview"
    if "selected_disease" not in st.session_state:
        st.session_state["selected_disease"] = "diabetes"
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "last_results" not in st.session_state:
        st.session_state["last_results"] = {}
    for did in DISEASE_ORDER:
        key = f"form_values_{did}"
        if key not in st.session_state:
            st.session_state[key] = dict(SAMPLE_PROFILES[did]["Moderate Risk"]["values"])


def _apply_sample_profile(disease_id: str, profile_name: str) -> None:
    """Populate session-state form defaults with the chosen sample profile."""
    profile_values = dict(SAMPLE_PROFILES[disease_id][profile_name]["values"])
    st.session_state[f"form_values_{disease_id}"] = profile_values
    # Sync individual widget keys so Streamlit immediately reflects new values
    for feat, val in profile_values.items():
        st.session_state[f"inp_{disease_id}_{feat}"] = val
    st.session_state[f"loaded_sample_{disease_id}"] = profile_name


def _render_disclaimer(extra_note: str | None = None) -> None:
    st.markdown(f'<div class="hp-disclaimer"><strong>ℹ️ {MEDICAL_DISCLAIMER}</strong></div>', unsafe_allow_html=True)
    if extra_note:
        st.markdown(f'<div class="hp-warning">⚠️ {extra_note}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Form input builders for each disease
# ---------------------------------------------------------------------------
def _num_input(
    disease_id: str,
    feat: str,
    min_val: float,
    max_val: float,
    default_val: float,
    step: float,
    is_int: bool = False,
) -> int | float:
    wkey = f"inp_{disease_id}_{feat}"
    if wkey not in st.session_state:
        st.session_state[wkey] = int(default_val) if is_int else float(default_val)
    if is_int:
        return int(
            st.number_input(
                FEATURE_LABELS[feat],
                min_value=int(min_val),
                max_value=int(max_val),
                step=int(step),
                help=FEATURE_HELP[feat],
                key=wkey,
            )
        )
    return float(
        st.number_input(
            FEATURE_LABELS[feat],
            min_value=float(min_val),
            max_value=float(max_val),
            step=float(step),
            format="%.2f" if step < 0.1 else "%.1f",
            help=FEATURE_HELP[feat],
            key=wkey,
        )
    )


def _cat_select(disease_id: str, feat: str, default_val: Any) -> Any:
    options_map = CATEGORICAL_OPTIONS[feat]
    option_keys = list(options_map.keys())
    wkey = f"inp_{disease_id}_{feat}"
    if wkey not in st.session_state or st.session_state[wkey] not in option_keys:
        st.session_state[wkey] = default_val if default_val in option_keys else option_keys[0]
    return st.selectbox(
        FEATURE_LABELS[feat],
        options=option_keys,
        format_func=lambda v: options_map.get(v, str(v)),
        help=FEATURE_HELP[feat],
        key=wkey,
    )


def _render_bmi_helper(disease_id: str) -> None:
    with st.expander("Need help calculating BMI? (Height & Weight Calculator)"):
        c1, c2, c3 = st.columns([1, 1, 1])
        height_cm = c1.number_input(
            "Height (cm)", min_value=100.0, max_value=230.0, value=170.0, step=1.0, key=f"bmi_h_{disease_id}"
        )
        weight_kg = c2.number_input(
            "Weight (kg)", min_value=25.0, max_value=250.0, value=72.0, step=0.5, key=f"bmi_w_{disease_id}"
        )
        bmi_calc = round(weight_kg / ((height_cm / 100.0) ** 2), 1)
        c3.metric("Calculated BMI", f"{bmi_calc:.1f} kg/m²")
        if st.button("Apply calculated BMI to form", key=f"apply_bmi_{disease_id}"):
            clamped = float(min(max(bmi_calc, 12.0), 70.0))
            st.session_state[f"inp_{disease_id}_bmi"] = clamped
            st.session_state[f"form_values_{disease_id}"]["bmi"] = clamped
            st.toast(f"Applied BMI {clamped:.1f} kg/m² to the form.", icon="✅")
            st.rerun()


def _render_diabetes_inputs(defaults: dict[str, Any]) -> dict[str, Any]:
    st.markdown("##### Demographics & History")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = _num_input("diabetes", "age", 18, 100, defaults["age"], 1, is_int=True)
    with c2:
        pregnancies = _num_input("diabetes", "pregnancies", 0, 20, defaults["pregnancies"], 1, is_int=True)
    with c3:
        diabetes_pedigree = _num_input(
            "diabetes", "diabetes_pedigree", 0.05, 2.60, defaults["diabetes_pedigree"], 0.01
        )

    st.markdown("##### Metabolic & Body Metrics")
    c4, c5, c6 = st.columns(3)
    with c4:
        glucose = _num_input("diabetes", "glucose", 40.0, 300.0, defaults["glucose"], 1.0)
    with c5:
        bmi = _num_input("diabetes", "bmi", 12.0, 70.0, defaults["bmi"], 0.1)
    with c6:
        blood_pressure = _num_input("diabetes", "blood_pressure", 30.0, 180.0, defaults["blood_pressure"], 1.0)

    c7, c8 = st.columns(2)
    with c7:
        insulin = _num_input("diabetes", "insulin", 10.0, 900.0, defaults["insulin"], 5.0)
    with c8:
        skin_thickness = _num_input("diabetes", "skin_thickness", 5.0, 100.0, defaults["skin_thickness"], 1.0)

    return {
        "pregnancies": pregnancies,
        "glucose": glucose,
        "blood_pressure": blood_pressure,
        "skin_thickness": skin_thickness,
        "insulin": insulin,
        "bmi": bmi,
        "diabetes_pedigree": diabetes_pedigree,
        "age": age,
    }


def _render_heart_inputs(defaults: dict[str, Any]) -> dict[str, Any]:
    st.markdown("##### Demographics & Resting Indicators")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = _num_input("heart", "age", 18, 100, defaults["age"], 1, is_int=True)
    with c2:
        sex = _cat_select("heart", "sex", defaults["sex"])
    with c3:
        cp = _cat_select("heart", "cp", defaults["cp"])

    c4, c5, c6 = st.columns(3)
    with c4:
        trestbps = _num_input("heart", "trestbps", 75.0, 240.0, defaults["trestbps"], 1.0)
    with c5:
        chol = _num_input("heart", "chol", 100.0, 600.0, defaults["chol"], 2.0)
    with c6:
        fbs = _cat_select("heart", "fbs", defaults["fbs"])

    st.markdown("##### ECG, Exercise Stress & Imaging Indicators")
    c7, c8, c9 = st.columns(3)
    with c7:
        restecg = _cat_select("heart", "restecg", defaults["restecg"])
    with c8:
        thalach = _num_input("heart", "thalach", 60.0, 220.0, defaults["thalach"], 1.0)
    with c9:
        exang = _cat_select("heart", "exang", defaults["exang"])

    c10, c11, c12, c13 = st.columns(4)
    with c10:
        oldpeak = _num_input("heart", "oldpeak", 0.0, 6.5, defaults["oldpeak"], 0.1)
    with c11:
        slope = _cat_select("heart", "slope", defaults["slope"])
    with c12:
        ca = _cat_select("heart", "ca", defaults["ca"])
    with c13:
        thal = _cat_select("heart", "thal", defaults["thal"])

    return {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }


def _render_stroke_inputs(defaults: dict[str, Any]) -> dict[str, Any]:
    st.markdown("##### Demographics & Lifestyle")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = _num_input("stroke", "age", 18.0, 100.0, max(float(defaults["age"]), 18.0), 1.0)
    with c2:
        gender = _cat_select("stroke", "gender", defaults["gender"])
    with c3:
        smoking_status = _cat_select("stroke", "smoking_status", defaults["smoking_status"])

    c4, c5, c6 = st.columns(3)
    with c4:
        ever_married = _cat_select("stroke", "ever_married", defaults["ever_married"])
    with c5:
        work_type = _cat_select("stroke", "work_type", defaults["work_type"])
    with c6:
        residence_type = _cat_select("stroke", "residence_type", defaults["residence_type"])

    st.markdown("##### Medical History & Metabolic Indicators")
    c7, c8, c9, c10 = st.columns(4)
    with c7:
        hypertension = _cat_select("stroke", "hypertension", defaults["hypertension"])
    with c8:
        heart_disease = _cat_select("stroke", "heart_disease", defaults["heart_disease"])
    with c9:
        avg_glucose_level = _num_input(
            "stroke", "avg_glucose_level", 40.0, 320.0, defaults["avg_glucose_level"], 1.0
        )
    with c10:
        bmi = _num_input("stroke", "bmi", 12.0, 70.0, defaults["bmi"], 0.1)

    return {
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "ever_married": ever_married,
        "work_type": work_type,
        "residence_type": residence_type,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi,
        "smoking_status": smoking_status,
    }


# ---------------------------------------------------------------------------
# Result Dashboard
# ---------------------------------------------------------------------------
def _render_result_dashboard(result: dict[str, Any]) -> None:
    st.markdown("---")
    st.subheader(f"📊 Screening Results — {result['disease_name']}")

    style = result["risk_style"]
    tier = result["risk_tier"]

    col_gauge, col_summary = st.columns([1.05, 1.35])
    with col_gauge:
        fig_gauge = build_risk_gauge(
            probability_pct=result["probability_pct"],
            risk_tier=tier,
            threshold_pct=result["threshold_pct"],
            risk_bands=result["risk_bands"],
        )
        st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})
        st.caption(
            f"Dark marker shows the screening decision threshold ({result['threshold_pct']:.0f}%), "
            f"tuned to prioritize sensitivity (recall)."
        )

    with col_summary:
        st.markdown(
            f"""
            <div class="hp-card">
                <span class="hp-risk-pill" style="background:{style['bg']}; color:{style['text']}; border:1px solid {style['border']};">
                    {tier.upper()} RISK · {result['probability_pct']:.1f}%
                </span>
                <div style="margin-top:0.8rem; font-size:0.96rem; color:#0F172A; line-height:1.55;">
                    Compared to a typical baseline profile (<strong>{result['baseline_probability_pct']:.1f}%</strong>),
                    your entered profile produces an estimated screening score of
                    <strong>{result['probability_pct']:.1f}%</strong> using the selected
                    <strong>{result['model_name']}</strong> model.
                </div>
                <div style="margin-top:0.85rem;">
                    <span class="hp-chip">Test ROC-AUC: {result['model_metrics']['roc_auc']:.3f}</span>
                    <span class="hp-chip">Sensitivity (Recall): {result['model_metrics']['recall']:.1%}</span>
                    <span class="hp-chip">F1-Score: {result['model_metrics']['f1']:.3f}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Quick highlight of top 3 risk-increasing drivers
        top_up = result["top_risk_factors"][:3]
        top_down = result["top_protective_factors"][:2]
        st.markdown("")
        c_up, c_dn = st.columns(2)
        with c_up:
            st.markdown("**🔺 Top Risk-Increasing Drivers**")
            if top_up:
                for item in top_up:
                    st.markdown(f"- **{item['label']}** (`{item['user_value']}`): **+{item['impact_pp']:.1f} pp**")
            else:
                st.caption("No strong upward risk drivers relative to baseline.")
        with c_dn:
            st.markdown("**🟢 Protective / Lowering Factors**")
            if top_down:
                for item in top_down:
                    st.markdown(f"- **{item['label']}** (`{item['user_value']}`): **{item['impact_pp']:.1f} pp**")
            else:
                st.caption("No major downward shifts relative to baseline.")

    # Prominent disclaimer on every result screen
    _render_disclaimer(DISEASE_INFO[result["disease_id"]]["caveat"])

    # Explainability chart + table
    tab_exp, tab_recs, tab_export = st.tabs(
        ["🔍 Factor Explainability", "💡 Preventive Guidance", "⬇️ Export Report"]
    )

    with tab_exp:
        st.markdown(
            "Positive bars (**rose**) push the predicted score **higher** than the dataset median/mode baseline; "
            "negative bars (**teal**) pull it **lower**. Impacts are computed via two-sided interventional feature attribution."
        )
        fig_factors = build_factor_chart(result["contributions"], top_n=8)
        st.plotly_chart(fig_factors, use_container_width=True, config={"displayModeBar": False})

        with st.expander("View full factor attribution table"):
            rows = []
            for c in result["contributions"]:
                row = {
                    "Feature": c["label"],
                    "Your Value": c["user_value"],
                    "Baseline": c["baseline_value"],
                    "Risk Shift (pp)": c["impact_pp"],
                    "Direction": c["direction"].capitalize(),
                }
                if c["log_odds_impact"] is not None:
                    row["Log-Odds SHAP"] = c["log_odds_impact"]
                rows.append(row)
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab_recs:
        st.markdown("These general, non-prescriptive steps align with your entered indicators:")
        for rec in result["recommendations"]:
            cls_mod = "hp-rec-high" if rec["priority"] == "High" else ("hp-rec-moderate" if rec["priority"] == "Moderate" else "")
            st.markdown(
                f"""
                <div class="hp-rec {cls_mod}">
                    <div class="hp-rec-cat">{rec['category']} · {rec['priority']} Priority</div>
                    <div class="hp-rec-title">{rec['title']}</div>
                    <div class="hp-rec-detail">{rec['detail']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_export:
        c1, c2 = st.columns(2)
        report_txt = format_report_text(result)
        report_json = json.dumps(result, indent=2, default=str)
        c1.download_button(
            "📄 Download Text Summary (.txt)",
            data=report_txt,
            file_name=f"healthpredict_{result['disease_id']}_report.txt",
            mime="text/plain",
            use_container_width=True,
        )
        c2.download_button(
            "🗂️ Download Structured Data (.json)",
            data=report_json,
            file_name=f"healthpredict_{result['disease_id']}_report.json",
            mime="application/json",
            use_container_width=True,
        )
        st.caption("Privacy note: Downloads are generated strictly in-memory inside your browser session.")


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_overview(meta: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="hp-hero">
            <div class="hp-hero-badge">ML-Powered Preventive Screening · Educational Tool</div>
            <h1>HealthPredict — Disease Risk Prediction</h1>
            <p>
                Estimate relative screening risk for <strong>Type 2 Diabetes</strong>,
                <strong>Heart Disease</strong>, and <strong>Stroke</strong> using validated
                scikit-learn pipelines, transparent feature explainability, and actionable
                preventive guidance — with zero server-side data storage.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    diseases = meta["diseases"]
    total_samples = sum(d["n_samples"] for d in diseases.values())
    avg_auc = sum(d["models"][d["selected_model"]]["test"]["roc_auc"] for d in diseases.values()) / len(diseases)
    avg_rec = sum(d["models"][d["selected_model"]]["test"]["recall"] for d in diseases.values()) / len(diseases)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="hp-kpi"><div class="hp-kpi-val">{len(diseases)}</div><div class="hp-kpi-lbl">Disease Modules</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="hp-kpi"><div class="hp-kpi-val">{total_samples:,}</div><div class="hp-kpi-lbl">Clinical Records</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="hp-kpi"><div class="hp-kpi-val">{avg_auc:.3f}</div><div class="hp-kpi-lbl">Avg Test ROC-AUC</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="hp-kpi"><div class="hp-kpi-val">{avg_rec:.1%}</div><div class="hp-kpi-lbl">Avg Recall (Sensitivity)</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Choose a Screening Module")
    cols = st.columns(3)
    for col, did in zip(cols, DISEASE_ORDER):
        info = DISEASE_INFO[did]
        d_meta = diseases[did]
        sel_name = d_meta["selected_model"]
        t_metrics = d_meta["models"][sel_name]["test"]
        with col:
            st.markdown(
                f"""
                <div class="hp-card">
                    <div class="hp-card-title">{info['icon']} {info['title']}</div>
                    <div class="hp-card-text">{info['tagline']}</div>
                    <div>
                        <span class="hp-chip">{sel_name}</span>
                        <span class="hp-chip">AUC {t_metrics['roc_auc']:.3f}</span>
                        <span class="hp-chip">Recall {t_metrics['recall']:.0%}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"Assess {info['short_title']} →", key=f"cta_{did}", use_container_width=True, type="primary"):
                st.session_state["selected_disease"] = did
                st.session_state["page"] = "Risk Assessment"
                st.rerun()

    st.markdown("### How HealthPredict Works")
    s1, s2, s3 = st.columns(3)
    s1.markdown(
        """
        <div class="hp-card">
            <div class="hp-card-title">1. Enter Health Metrics</div>
            <div class="hp-card-text">
                Use your own lab/lifestyle values with built-in range validation and tooltips,
                or load Low / Moderate / High Risk sample profiles for instant exploration.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s2.markdown(
        """
        <div class="hp-card">
            <div class="hp-card-title">2. Explainable ML Screening</div>
            <div class="hp-card-text">
                Each model was benchmarked across Logistic Regression, Random Forest, and
                Gradient Boosting using 5-fold stratified CV prioritizing recall (sensitivity).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s3.markdown(
        """
        <div class="hp-card">
            <div class="hp-card-title">3. Understand & Act Safely</div>
            <div class="hp-card-text">
                See exactly which factors push risk up or down relative to baseline, receive
                personalized non-prescriptive guidance, and export a summary for your doctor.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_disclaimer()


def page_assessment(meta: dict[str, Any]) -> None:
    st.title("🩺 Disease Risk Assessment")

    # Module selector pills
    selected = st.segmented_control(
        "Select screening module",
        options=DISEASE_ORDER,
        format_func=lambda d: f"{DISEASE_INFO[d]['icon']} {DISEASE_INFO[d]['short_title']}",
        default=st.session_state["selected_disease"],
        key="disease_selector_ctrl",
    )
    if selected and selected != st.session_state["selected_disease"]:
        st.session_state["selected_disease"] = selected
    disease_id = st.session_state["selected_disease"]
    info = DISEASE_INFO[disease_id]
    d_meta = meta["diseases"][disease_id]

    st.markdown(f"### {info['icon']} {info['title']}")
    st.caption(f"{info['clinical_note']}  |  Model: **{d_meta['selected_model']}**  |  Dataset: {info['dataset']}")

    # Quick Sample Profile Loader bar
    st.markdown("**Quick Demo Profiles:**")
    p_cols = st.columns([1, 1, 1, 1.4])
    for idx, profile_name in enumerate(["Low Risk", "Moderate Risk", "High Risk"]):
        if p_cols[idx].button(
            f"Load {profile_name}",
            key=f"btn_sample_{disease_id}_{profile_name}",
            use_container_width=True,
            help=SAMPLE_PROFILES[disease_id][profile_name]["description"],
        ):
            _apply_sample_profile(disease_id, profile_name)
            st.toast(f"Loaded {profile_name} sample for {info['short_title']}.", icon="📋")
            st.rerun()
    loaded_sample = st.session_state.get(f"loaded_sample_{disease_id}")
    if loaded_sample:
        p_cols[3].caption(f"Loaded: **{loaded_sample}** — {SAMPLE_PROFILES[disease_id][loaded_sample]['description']}")

    # Optional BMI helper for diseases with BMI
    if disease_id in {"diabetes", "stroke"}:
        _render_bmi_helper(disease_id)

    defaults = st.session_state[f"form_values_{disease_id}"]
    with st.form(key=f"assess_form_{disease_id}", border=True):
        if disease_id == "diabetes":
            payload = _render_diabetes_inputs(defaults)
        elif disease_id == "heart":
            payload = _render_heart_inputs(defaults)
        else:
            payload = _render_stroke_inputs(defaults)

        st.markdown("")
        submitted = st.form_submit_button(
            f"Run {info['short_title']} Risk Assessment",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            with st.spinner("Running screening model and computing factor attributions..."):
                result = predict_disease_risk(disease_id, payload)
            st.session_state[f"form_values_{disease_id}"] = result["inputs"]
            st.session_state["last_results"][disease_id] = result
            st.session_state["history"].append(
                {
                    "timestamp": result["timestamp"],
                    "disease_id": result["disease_id"],
                    "disease_name": result["disease_name"],
                    "model_name": result["model_name"],
                    "probability_pct": result["probability_pct"],
                    "risk_tier": result["risk_tier"],
                    "top_driver": (
                        result["contributions"][0]["label"] if result["contributions"] else "—"
                    ),
                }
            )
        except Exception as exc:
            st.error(f"Could not complete prediction: {exc}")

    if disease_id in st.session_state["last_results"]:
        _render_result_dashboard(st.session_state["last_results"][disease_id])
    else:
        _render_disclaimer()


def page_history() -> None:
    st.title("🕒 Session Assessment History")
    st.caption(
        "Privacy by default: Assessments are stored only in your current browser session memory "
        "and are never persisted or logged on any server."
    )

    history: list[dict[str, Any]] = st.session_state.get("history", [])
    if not history:
        st.info("No assessments run yet in this session. Head to **Risk Assessment** to run your first screening.")
        if st.button("Go to Risk Assessment →", type="primary"):
            st.session_state["page"] = "Risk Assessment"
            st.rerun()
        return

    df_hist = pd.DataFrame(history)
    fig = build_history_trend_chart(history)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    display_df = df_hist.rename(
        columns={
            "timestamp": "Timestamp (UTC)",
            "disease_name": "Condition",
            "model_name": "Model",
            "probability_pct": "Risk Score (%)",
            "risk_tier": "Risk Tier",
            "top_driver": "Top Contributing Factor",
        }
    )[["Timestamp (UTC)", "Condition", "Model", "Risk Score (%)", "Risk Tier", "Top Contributing Factor"]]

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns([1, 1])
    c1.download_button(
        "⬇️ Export Session History (.csv)",
        data=display_df.to_csv(index=False),
        file_name="healthpredict_session_history.csv",
        mime="text/csv",
        use_container_width=True,
    )
    if c2.button("🗑️ Clear Session History", use_container_width=True):
        st.session_state["history"] = []
        st.rerun()

    _render_disclaimer()


def page_performance(meta: dict[str, Any]) -> None:
    st.title("📈 Model Performance & Methodology")
    st.caption(
        f"Selection policy: `{meta['selection_policy']}` — prioritizing **Recall (Sensitivity)** "
        "alongside **ROC-AUC** on 5-fold stratified cross-validation to minimize false negatives."
    )

    disease_tabs = st.tabs([f"{DISEASE_INFO[d]['icon']} {DISEASE_INFO[d]['short_title']}" for d in DISEASE_ORDER])

    for tab, did in zip(disease_tabs, DISEASE_ORDER):
        with tab:
            d_meta = meta["diseases"][did]
            sel = d_meta["selected_model"]
            st.markdown(f"### {d_meta['name']} — Selected: **{sel}**")
            st.caption(
                f"Dataset: **{d_meta['dataset_source']}** | "
                f"Records: **{d_meta['n_samples']:,}** (Train: {d_meta['n_train']:,}, Test: {d_meta['n_test']:,}) | "
                f"Positive Class Rate: **{d_meta['positive_rate']:.1%}** | "
                f"Class Weighting: `{d_meta['class_weight_strategy']}` | "
                f"Threshold: **{d_meta['threshold']:.2f}**"
            )

            # Summary metrics table
            rows = []
            for m_name, m_info in d_meta["models"].items():
                rows.append(
                    {
                        "Model": f"{m_name} ★" if m_name == sel else m_name,
                        "CV ROC-AUC": m_info["cv"]["roc_auc"],
                        "CV Recall": m_info["cv"]["recall"],
                        "Test ROC-AUC": m_info["test"]["roc_auc"],
                        "Test Recall": m_info["test"]["recall"],
                        "Test Precision": m_info["test"]["precision"],
                        "Test F1": m_info["test"]["f1"],
                        "Test Accuracy": m_info["test"]["accuracy"],
                        "Brier Score": m_info["test"]["brier_score"],
                        "Selection Score": m_info["selection_score"],
                    }
                )
            st.dataframe(
                pd.DataFrame(rows).style.format(
                    {
                        "CV ROC-AUC": "{:.3f}",
                        "CV Recall": "{:.3f}",
                        "Test ROC-AUC": "{:.3f}",
                        "Test Recall": "{:.3f}",
                        "Test Precision": "{:.3f}",
                        "Test F1": "{:.3f}",
                        "Test Accuracy": "{:.3f}",
                        "Brier Score": "{:.3f}",
                        "Selection Score": "{:.3f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

            c_roc, c_cm = st.columns([1.35, 0.9])
            with c_roc:
                st.markdown("#### Test-Set ROC Curves")
                st.plotly_chart(
                    build_roc_comparison_chart(d_meta["models"], sel),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
            with c_cm:
                st.markdown(f"#### Confusion Matrix ({sel})")
                st.plotly_chart(
                    build_confusion_matrix_chart(d_meta["models"][sel]["confusion_matrix"]),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
                cm = d_meta["models"][sel]["confusion_matrix"]
                tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
                st.caption(f"TP: {tp} · FN: {fn} · FP: {fp} · TN: {tn} (threshold = {d_meta['threshold']:.2f})")

            st.markdown(f"#### Global Feature Importance ({sel})")
            st.plotly_chart(
                build_global_importance_chart(d_meta["global_importances"]),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    _render_disclaimer()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    _init_session_state()

    try:
        meta = get_metadata()
        warm_models()
    except Exception as exc:
        st.error(
            f"Unable to load HealthPredict ML artifacts: {exc}\n\n"
            "Run `python ml/download_data.py && python ml/train_models.py` to generate them."
        )
        st.stop()

    with st.sidebar:
        st.markdown('<div class="hp-sidebar-brand">🩺 HealthPredict</div>', unsafe_allow_html=True)
        st.markdown('<div class="hp-sidebar-sub">Explainable Disease Risk Screening</div>', unsafe_allow_html=True)

        pages = ["Overview", "Risk Assessment", "Assessment History", "Model Performance"]
        current_idx = pages.index(st.session_state["page"]) if st.session_state["page"] in pages else 0
        chosen_page = st.radio("Navigation", pages, index=current_idx, label_visibility="collapsed")
        st.session_state["page"] = chosen_page

        st.markdown("---")
        st.markdown("**Quick Launch**")
        for did in DISEASE_ORDER:
            info = DISEASE_INFO[did]
            if st.button(f"{info['icon']} {info['short_title']}", key=f"side_{did}", use_container_width=True):
                st.session_state["selected_disease"] = did
                st.session_state["page"] = "Risk Assessment"
                st.rerun()

        st.markdown("---")
        hist_count = len(st.session_state.get("history", []))
        st.caption(f"Session assessments: **{hist_count}**")
        st.caption("🔒 Privacy-first: no user health data is saved or sent to external services.")
        st.caption("⚠️ Educational screening only — not medical advice.")

    page = st.session_state["page"]
    if page == "Overview":
        page_overview(meta)
    elif page == "Risk Assessment":
        page_assessment(meta)
    elif page == "Assessment History":
        page_history()
    elif page == "Model Performance":
        page_performance(meta)


if __name__ == "__main__":
    main()
