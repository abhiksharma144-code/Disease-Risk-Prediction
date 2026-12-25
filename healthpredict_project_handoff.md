# Project Handoff: HealthPredict – Disease Risk Prediction

## 1. Project Overview
**HealthPredict** is a machine learning-powered web application that estimates an individual's risk for common chronic diseases based on self-reported health metrics, lifestyle habits, and clinical indicators. The goal is to provide an intuitive, accessible, and educational screening tool—not a medical diagnosis—with clear risk visualizations and actionable preventive guidance.

* **Target Audience:** General users looking to understand their health risk factors and students/evaluators reviewing an end-to-end ML application.
* **Primary Disclaimer:** Must clearly state on all result screens that predictions are for informational purposes only and do not constitute medical advice.

---

## 2. Scope & Core Features (MVP)
To keep the build focused and reliable, target the following core modules first:

1. **Multi-Disease Risk Assessment (Pick 2–3 to start):**
   * **Type 2 Diabetes Risk** (e.g., based on Pima Indians Diabetes dataset features: glucose, BMI, age, blood pressure, insulin/family history).
   * **Cardiovascular / Heart Disease Risk** (e.g., based on UCI Heart Disease dataset: age, sex, chest pain type, resting BP, cholesterol, max heart rate).
   * **Hypertension / Stroke Risk** (optional stretch module).
2. **User Input Interface:**
   * Clean, step-by-step or grouped form for entering health parameters.
   * Built-in input validation with sensible min/max ranges and helpful tooltips explaining medical terms (e.g., what BMI or resting BP means).
   * Quick "Load Sample Profile" buttons (Low Risk / High Risk) for easy testing and demos.
3. **Prediction & Explainability Dashboard:**
   * Risk probability score (e.g., percentage + Low / Moderate / High risk badge).
   * **Feature Contribution / Explainability:** Highlight the top 3–5 factors driving the user's score (e.g., using SHAP values or feature importances).
   * Personalized, non-prescriptive lifestyle recommendations based on elevated risk factors.
4. **Assessment History (Optional for v1.1):**
   * Allow users to view past assessments stored locally (`localStorage`) or in a lightweight database.

---

## 3. Recommended Tech Stack
* **Frontend:** React (Vite) or Next.js + Tailwind CSS + Recharts (for risk gauges and feature impact charts).
* **Backend / API:** Python FastAPI (preferred for seamless ML integration) or Flask.
* **Machine Learning:** `scikit-learn` (Logistic Regression, Random Forest, Gradient Boosting/XGBoost), `pandas`, `numpy`, `shap` (for explainability), `joblib` (model serialization).
* **Database (if persistence is added):** SQLite for local dev, PostgreSQL for production.

---

## 4. Architecture & Data Flow
1. **Training Pipeline (`ml/`):**
   * Load cleaned public datasets (e.g., UCI Heart Disease, Pima Diabetes).
   * Handle missing values, scale numerical features, encode categorical variables.
   * Train and compare baseline models (Logistic Regression vs. Random Forest vs. XGBoost).
   * Evaluate using **ROC-AUC**, **Recall (Sensitivity)**, **Precision**, and **F1-Score** (prioritize Recall to minimize false negatives in health screening).
   * Export the best pipeline (preprocessor + model) as `.joblib` artifacts.
2. **Backend API (`backend/`):**
   * `GET /api/health` — Service health check.
   * `GET /api/models` — Metadata about available disease models and required fields.
   * `POST /api/predict/{disease_id}` — Accepts validated JSON payload, runs inference, returns probability, risk tier, top contributing factors, and general recommendations.
3. **Frontend (`frontend/`):**
   * Fetches model schema or uses typed form schemas.
   * Submits user data to `/api/predict/{disease_id}`.
   * Renders visual gauge, key driver bar chart, and clear next-step guidance.

---

## 5. Suggested Repository Structure
```text
healthpredict/
├── ml/
│   ├── data/                # Raw and processed datasets (gitignored if large)
│   ├── notebooks/           # EDA and model experimentation
│   ├── train_diabetes.py    # Training & export script
│   ├── train_heart.py       # Training & export script
│   └── artifacts/           # Saved .joblib pipelines & metadata.json
├── backend/
│   ├── main.py              # FastAPI app entry point
│   ├── schemas.py           # Pydantic request/response models
│   ├── predictor.py         # Model loading, inference & explainability logic
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/      # Input forms, RiskGauge, FactorChart, Disclaimer
│   │   ├── pages/           # Home, Assess, Results
│   │   └── services/api.ts  # API client
│   └── package.json
├── README.md
└── HANDOFF.md
```

---

## 6. Key Guidelines for Antigravity
* **Data & ML First:** Build and verify the training scripts and serialize at least one working model pipeline before wiring up complex UI components.
* **Strict Input Validation:** Ensure backend Pydantic schemas reject out-of-range physiological values (e.g., negative age or BMI).
* **No Silent Failures:** Include clear error states in the UI if the backend is unreachable or returns a validation error.
* **UI/UX Tone:** Keep the design calm, clinical, trustworthy, and accessible (high contrast, mobile-responsive, clear typography).
* **Privacy by Default:** Do not log or persist sensitive user health inputs on the server unless explicitly requested.

---

## 7. Immediate Next Steps (Execution Checklist)
- [ ] Initialize repo structure (`ml/`, `backend/`, `frontend/`).
- [ ] Set up Python virtual environment and install ML + FastAPI dependencies.
- [ ] Train and save the initial Diabetes and Heart Disease model artifacts (`joblib`).
- [ ] Build FastAPI `/api/predict/{disease_id}` endpoint with Pydantic validation.
- [ ] Scaffold React + Tailwind frontend with assessment form and results dashboard.
- [ ] Integrate frontend with backend and test with sample Low/High risk profiles.