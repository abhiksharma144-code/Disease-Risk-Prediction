"""Field schemas, metadata, and Pydantic validation models for HealthPredict."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

DISEASE_ORDER = ["diabetes", "heart", "stroke"]

DISEASE_INFO: dict[str, dict[str, Any]] = {
    "diabetes": {
        "id": "diabetes",
        "title": "Type 2 Diabetes Risk",
        "short_title": "Diabetes",
        "icon": "🩸",
        "tagline": "Metabolic risk screening based on glucose, BMI, blood pressure, insulin, and age.",
        "dataset": "Pima Indians Diabetes Database (NIDDK / UCI)",
        "accent": "#0F766E",
        "clinical_note": (
            "Elevated glucose, higher BMI, and family history are primary metabolic risk drivers. "
            "Confirm screening results with HbA1c or fasting plasma glucose testing."
        ),
        "caveat": (
            "Note: The Pima dataset primarily includes adult women aged 21+; "
            "generalizability to other demographics may vary."
        ),
    },
    "heart": {
        "id": "heart",
        "title": "Cardiovascular / Heart Disease Risk",
        "short_title": "Heart Disease",
        "icon": "❤️",
        "tagline": "Cardiac risk screening from blood pressure, cholesterol, ECG, and exercise indicators.",
        "dataset": "UCI Heart Disease Dataset (Cleveland Clinic)",
        "accent": "#BE123C",
        "clinical_note": (
            "Chest pain patterns, ST depression during exercise, and vessel imaging strongly drive cardiac risk. "
            "Seek immediate medical care for acute chest pain, shortness of breath, or radiating pain."
        ),
        "caveat": (
            "Note: Clinical fields such as ST depression (oldpeak), fluoroscopy vessels (ca), "
            "and thalassemia test results typically come from cardiac stress testing or imaging."
        ),
    },
    "stroke": {
        "id": "stroke",
        "title": "Stroke Risk",
        "short_title": "Stroke",
        "icon": "🧠",
        "tagline": "Cerebrovascular risk screening using vascular, metabolic, and lifestyle factors.",
        "dataset": "Healthcare Stroke Prediction Dataset",
        "accent": "#1D4ED8",
        "clinical_note": (
            "Because stroke events are rare in the general population (~5%), this model uses balanced "
            "class weighting to prioritize sensitivity. Scores reflect relative screening risk, not population incidence."
        ),
        "caveat": (
            "Warning: If someone experiences Face drooping, Arm weakness, or Speech difficulty, "
            "call emergency services immediately (F.A.S.T.)."
        ),
    },
}

FEATURE_LABELS: dict[str, str] = {
    # Diabetes
    "pregnancies": "Pregnancies",
    "glucose": "Plasma Glucose (mg/dL)",
    "blood_pressure": "Diastolic Blood Pressure (mm Hg)",
    "skin_thickness": "Triceps Skin Fold (mm)",
    "insulin": "2-Hour Serum Insulin (µU/mL)",
    "bmi": "Body Mass Index (BMI, kg/m²)",
    "diabetes_pedigree": "Diabetes Pedigree Function",
    "age": "Age (years)",
    # Heart
    "sex": "Biological Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol": "Serum Cholesterol (mg/dL)",
    "fbs": "Fasting Blood Sugar > 120 mg/dL",
    "restecg": "Resting ECG Result",
    "thalach": "Max Heart Rate Achieved (bpm)",
    "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression (Oldpeak)",
    "slope": "Peak Exercise ST Slope",
    "ca": "Major Vessels Colored (0–3)",
    "thal": "Thalassemia Stress Result",
    # Stroke
    "gender": "Gender",
    "hypertension": "History of Hypertension",
    "heart_disease": "History of Heart Disease",
    "ever_married": "Ever Married",
    "work_type": "Work Type",
    "residence_type": "Residence Type",
    "avg_glucose_level": "Average Glucose Level (mg/dL)",
    "smoking_status": "Smoking Status",
}

FEATURE_HELP: dict[str, str] = {
    "pregnancies": "Number of times pregnant (enter 0 if not applicable).",
    "glucose": "Plasma glucose concentration 2 hours after an oral glucose tolerance test (normal fasting < 100 mg/dL; 2h < 140 mg/dL).",
    "blood_pressure": "Diastolic (bottom number) blood pressure in mm Hg (typical normal: 60–80 mm Hg).",
    "skin_thickness": "Triceps skin fold thickness in mm, an indicator of subcutaneous body fat (typical: 15–35 mm).",
    "insulin": "2-hour serum insulin in µU/mL (typical fasting/baseline: 16–166 µU/mL).",
    "bmi": "Weight in kg divided by height in meters squared (healthy range: 18.5–24.9 kg/m²).",
    "diabetes_pedigree": "Score reflecting genetic likelihood of diabetes based on family history (typical: 0.08–2.4; median ~0.37).",
    "age": "Current age in completed years.",
    "sex": "Biological sex recorded on clinical lab reports.",
    "cp": "Type of chest discomfort experienced (asymptomatic often reflects silent ischemia in UCI records).",
    "trestbps": "Systolic (top number) resting blood pressure on admission/clinic visit (normal < 120 mm Hg).",
    "chol": "Total serum cholesterol in mg/dL (desirable < 200 mg/dL).",
    "fbs": "Whether fasting blood sugar exceeds 120 mg/dL.",
    "restecg": "Resting electrocardiogram (ECG) finding.",
    "thalach": "Maximum heart rate reached during exercise testing (rough guide: ~220 minus age).",
    "exang": "Chest pain or discomfort triggered by physical exertion.",
    "oldpeak": "ST segment depression induced by exercise relative to rest (mm; 0.0 = none).",
    "slope": "Slope of the peak exercise ST segment on ECG.",
    "ca": "Number of major coronary vessels (0–3) visible by fluoroscopy imaging.",
    "thal": "Thallium stress test blood flow pattern.",
    "gender": "Reported gender category matching the dataset schema.",
    "hypertension": "Prior clinical diagnosis of high blood pressure.",
    "heart_disease": "Prior clinical diagnosis of coronary or cardiovascular disease.",
    "ever_married": "Marital status demographic variable used in the dataset.",
    "work_type": "Primary employment or lifestyle activity category.",
    "residence_type": "Urban or rural living environment.",
    "avg_glucose_level": "Average blood glucose level in mg/dL (typical normal ~70–110 mg/dL).",
    "smoking_status": "Self-reported tobacco smoking history.",
}

# Categorical display option maps (internal_value -> display_label)
CATEGORICAL_OPTIONS: dict[str, dict[Any, str]] = {
    "sex": {1: "Male", 0: "Female"},
    "cp": {
        0: "Typical Angina",
        1: "Atypical Angina",
        2: "Non-anginal Pain",
        3: "Asymptomatic",
    },
    "fbs": {0: "No (≤ 120 mg/dL)", 1: "Yes (> 120 mg/dL)"},
    "restecg": {
        0: "Normal",
        1: "ST-T Wave Abnormality",
        2: "Left Ventricular Hypertrophy",
    },
    "exang": {0: "No", 1: "Yes"},
    "slope": {0: "Upsloping", 1: "Flat", 2: "Downsloping"},
    "ca": {0: "0 vessels", 1: "1 vessel", 2: "2 vessels", 3: "3 vessels"},
    "thal": {1: "Normal", 2: "Fixed Defect", 3: "Reversible Defect"},
    "gender": {"Female": "Female", "Male": "Male", "Other": "Other"},
    "hypertension": {0: "No", 1: "Yes"},
    "heart_disease": {0: "No", 1: "Yes"},
    "ever_married": {"Yes": "Yes", "No": "No"},
    "work_type": {
        "Private": "Private Sector",
        "Self-employed": "Self-employed",
        "Govt_job": "Government Job",
        "Never_worked": "Not Working / Student",
        "children": "Child / Dependent",
    },
    "residence_type": {"Urban": "Urban", "Rural": "Rural"},
    "smoking_status": {
        "never smoked": "Never Smoked",
        "formerly smoked": "Formerly Smoked",
        "smokes": "Currently Smokes",
        "Unknown": "Prefer not to say / Unknown",
    },
}


class DiabetesInput(BaseModel):
    pregnancies: int = Field(ge=0, le=20)
    glucose: float = Field(ge=40.0, le=300.0)
    blood_pressure: float = Field(ge=30.0, le=180.0)
    skin_thickness: float = Field(ge=5.0, le=100.0)
    insulin: float = Field(ge=10.0, le=900.0)
    bmi: float = Field(ge=12.0, le=70.0)
    diabetes_pedigree: float = Field(ge=0.05, le=2.60)
    age: int = Field(ge=18, le=100)


class HeartInput(BaseModel):
    age: int = Field(ge=18, le=100)
    sex: Literal[0, 1]
    cp: Literal[0, 1, 2, 3]
    trestbps: float = Field(ge=75.0, le=240.0)
    chol: float = Field(ge=100.0, le=600.0)
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: float = Field(ge=60.0, le=220.0)
    exang: Literal[0, 1]
    oldpeak: float = Field(ge=0.0, le=6.5)
    slope: Literal[0, 1, 2]
    ca: Literal[0, 1, 2, 3]
    thal: Literal[1, 2, 3]


class StrokeInput(BaseModel):
    gender: Literal["Female", "Male", "Other"]
    age: float = Field(ge=1.0, le=100.0)
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(ge=40.0, le=320.0)
    bmi: float = Field(ge=12.0, le=70.0)
    smoking_status: Literal["never smoked", "formerly smoked", "smokes", "Unknown"]


INPUT_MODELS: dict[str, type[BaseModel]] = {
    "diabetes": DiabetesInput,
    "heart": HeartInput,
    "stroke": StrokeInput,
}


def validate_inputs(disease_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Validate raw UI payload with Pydantic and return clean typed dict."""
    if disease_id not in INPUT_MODELS:
        raise ValueError(f"Unsupported disease_id: {disease_id}")
    try:
        validated = INPUT_MODELS[disease_id].model_validate(payload)
    except ValidationError as exc:
        messages = [
            f"{FEATURE_LABELS.get(str(err['loc'][0]), err['loc'][0])}: {err['msg']}"
            for err in exc.errors()
        ]
        raise ValueError("Invalid input values — " + "; ".join(messages)) from exc
    return validated.model_dump()


def format_feature_value(feature: str, value: Any) -> str:
    """Format a feature value cleanly for display in tables and explanation labels."""
    if feature in CATEGORICAL_OPTIONS:
        mapping = CATEGORICAL_OPTIONS[feature]
        if value in mapping:
            return mapping[value]
        try:
            int_val = int(float(value))
            if int_val in mapping:
                return mapping[int_val]
        except (TypeError, ValueError):
            pass
    if isinstance(value, float):
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)
