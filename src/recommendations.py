"""Personalized, non-prescriptive preventive health guidance for HealthPredict."""

from __future__ import annotations

from typing import Any

MEDICAL_DISCLAIMER = (
    "Medical Disclaimer: HealthPredict is an educational ML screening tool for informational "
    "purposes only. It does NOT provide a medical diagnosis, prognosis, or treatment plan. "
    "Always consult a qualified healthcare professional before making medical decisions."
)


def generate_recommendations(
    disease_id: str,
    inputs: dict[str, Any],
    risk_tier: str,
    top_risk_factors: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Return personalized, evidence-informed preventive actions."""
    recs: list[dict[str, str]] = []
    seen_titles: set[str] = set()

    def add(category: str, title: str, detail: str, priority: str = "Standard") -> None:
        if title not in seen_titles:
            seen_titles.add(title)
            recs.append(
                {
                    "category": category,
                    "title": title,
                    "detail": detail,
                    "priority": priority,
                }
            )

    # Risk-tier baseline clinical guidance
    if risk_tier == "High":
        add(
            "Clinical Follow-Up",
            "Schedule a preventive medical check-up",
            (
                "Your screening score falls in the higher-risk tier. Consider booking a visit with a "
                "primary care physician to review these metrics with formal diagnostic lab testing."
            ),
            priority="High",
        )
    elif risk_tier == "Moderate":
        add(
            "Clinical Follow-Up",
            "Discuss routine screening with your doctor",
            (
                "A moderate score highlights one or more elevated indicators worth tracking over time "
                "through periodic blood work and blood pressure checks."
            ),
            priority="Moderate",
        )

    # Disease-specific, value-triggered guidance
    if disease_id == "diabetes":
        glucose = float(inputs.get("glucose", 0))
        bmi = float(inputs.get("bmi", 0))
        bp = float(inputs.get("blood_pressure", 0))
        insulin = float(inputs.get("insulin", 0))
        pedigree = float(inputs.get("diabetes_pedigree", 0))
        age = float(inputs.get("age", 0))

        if glucose >= 140:
            add(
                "Glycemic Health",
                "Ask about HbA1c and fasting glucose testing",
                "Your entered glucose value is above typical normal levels. Pair laboratory screening with fiber-rich meals, reduced refined sugars, and post-meal light walks.",
                priority="High",
            )
        elif glucose >= 110:
            add(
                "Glycemic Health",
                "Support steady blood sugar",
                "Favor whole grains, legumes, lean proteins, and non-starchy vegetables to help flatten blood sugar spikes across the day.",
                priority="Moderate",
            )

        if bmi >= 30:
            add(
                "Weight & Activity",
                "Target gradual, sustainable movement habits",
                "Even a modest 5–7% reduction in body weight combined with 150 minutes/week of brisk walking or cycling substantially improves insulin sensitivity.",
                priority="High",
            )
        elif bmi >= 25:
            add(
                "Weight & Activity",
                "Build consistent aerobic + strength routines",
                "Combining regular cardio with 2 days/week of resistance training improves muscle glucose uptake and metabolic health.",
                priority="Moderate",
            )

        if bp >= 85:
            add(
                "Blood Pressure",
                "Monitor blood pressure and sodium intake",
                "Limiting excess dietary sodium (< 2,300 mg/day), managing stress, and prioritizing quality sleep help support healthy blood pressure.",
                priority="Moderate",
            )

        if insulin >= 170:
            add(
                "Metabolic Health",
                "Review insulin resistance markers",
                "Elevated 2-hour insulin can signal early insulin resistance. Regular physical activity and reducing ultra-processed carbohydrates can help.",
                priority="Moderate",
            )

        if pedigree >= 0.6 or age >= 45:
            add(
                "Screening Cadence",
                "Maintain regular diabetes screening",
                "Family history and age are non-modifiable factors, making periodic preventive glucose or HbA1c checks especially valuable.",
                priority="Standard",
            )

    elif disease_id == "heart":
        trestbps = float(inputs.get("trestbps", 0))
        chol = float(inputs.get("chol", 0))
        fbs = int(inputs.get("fbs", 0))
        exang = int(inputs.get("exang", 0))
        oldpeak = float(inputs.get("oldpeak", 0))
        thalach = float(inputs.get("thalach", 0))
        age = float(inputs.get("age", 0))

        if exang == 1 or oldpeak >= 1.5:
            add(
                "Cardiac Care",
                "Review exercise symptoms with a cardiologist",
                "Exercise-induced discomfort or ST depression warrants professional cardiac evaluation before starting strenuous new exercise programs.",
                priority="High",
            )

        if trestbps >= 140:
            add(
                "Blood Pressure",
                "Track home blood pressure readings",
                "Consistent resting blood pressure above 140 mm Hg increases cardiovascular strain. A DASH-style diet low in sodium and medical follow-up can help.",
                priority="High",
            )
        elif trestbps >= 125:
            add(
                "Blood Pressure",
                "Keep systolic pressure in check",
                "Regular aerobic activity, limiting alcohol, and potassium-rich whole foods (vegetables, beans, fruit) support healthy vascular tone.",
                priority="Moderate",
            )

        if chol >= 240:
            add(
                "Lipids & Nutrition",
                "Review a full lipid panel (LDL / HDL / Triglycerides)",
                "Total cholesterol ≥ 240 mg/dL is elevated. Emphasize soluble fiber (oats, flax, beans), nuts, olive oil, and fatty fish while cutting trans/saturated fats.",
                priority="High",
            )
        elif chol >= 200:
            add(
                "Lipids & Nutrition",
                "Adopt heart-healthy dietary fats",
                "Swap refined snacks and heavy fried foods for Mediterranean-style meals rich in unsaturated fats and leafy greens.",
                priority="Moderate",
            )

        if fbs == 1:
            add(
                "Glycemic Health",
                "Manage cardiovascular and blood sugar risk together",
                "Elevated fasting blood sugar increases arterial stress; managing glucose and lipids together delivers compounding heart benefits.",
                priority="Moderate",
            )

        if thalach < 130 and age < 65:
            add(
                "Cardiorespiratory Fitness",
                "Ask before ramping up exercise intensity",
                "If low peak heart rate wasn't caused by rate-limiting medication, discuss safe graded conditioning with your clinician.",
                priority="Standard",
            )

    elif disease_id == "stroke":
        hypertension = int(inputs.get("hypertension", 0))
        heart_disease = int(inputs.get("heart_disease", 0))
        glucose = float(inputs.get("avg_glucose_level", 0))
        bmi = float(inputs.get("bmi", 0))
        smoking = str(inputs.get("smoking_status", "Unknown"))

        if smoking == "smokes":
            add(
                "Tobacco Cessation",
                "Prioritize smoking cessation support",
                "Smoking strongly elevates stroke risk by damaging blood vessels and increasing clot likelihood. Counseling or cessation programs double quit success.",
                priority="High",
            )
        elif smoking == "formerly smoked":
            add(
                "Vascular Recovery",
                "Stay tobacco-free",
                "Every smoke-free year continues reducing vascular inflammation and lowering long-term stroke risk—keep up the momentum!",
                priority="Standard",
            )

        if hypertension == 1:
            add(
                "Blood Pressure",
                "Keep blood pressure consistently managed",
                "Hypertension is the single strongest modifiable risk factor for stroke. Monitor readings regularly and follow your clinician's care plan.",
                priority="High",
            )

        if heart_disease == 1:
            add(
                "Cardiac & Stroke Link",
                "Coordinate ongoing cardiovascular care",
                "Certain heart conditions increase clot risk. Regular follow-up helps keep heart rhythm, blood pressure, and circulation protected.",
                priority="High",
            )

        if glucose >= 140:
            add(
                "Glycemic Health",
                "Address elevated average blood glucose",
                "Chronic high blood sugar injures small cerebral blood vessels over time. Discuss HbA1c monitoring and balanced low-glycemic nutrition.",
                priority="High",
            )

        if bmi >= 28:
            add(
                "Weight & Activity",
                "Include daily brisk movement",
                "Aiming for 30 minutes of moderate movement most days improves blood pressure, glucose regulation, and cerebrovascular health.",
                priority="Moderate",
            )

        add(
            "Emergency Awareness",
            "Know the F.A.S.T. stroke warning signs",
            "Face drooping, Arm weakness, Speech difficulty, Time to call emergency services immediately. Early treatment saves brain tissue.",
            priority="Standard",
        )

    # Always add universal lifestyle reinforcement if list is short
    if len(recs) < 3:
        add(
            "Preventive Habits",
            "Protect sleep, stress recovery, and routine check-ups",
            "Aim for 7–9 hours of restful sleep, regular physical activity, a whole-food diet, and annual preventive health visits.",
            priority="Standard",
        )

    # Keep concise, prioritized list (max 5)
    priority_rank = {"High": 0, "Moderate": 1, "Standard": 2}
    recs.sort(key=lambda r: priority_rank.get(r["priority"], 3))
    return recs[:5]
