# 🩺 HealthPredict — Disease Risk Prediction

An end-to-end, explainable machine learning web application built with **Streamlit** and **scikit-learn** that estimates an individual's relative screening risk for **Type 2 Diabetes**, **Cardiovascular / Heart Disease**, and **Stroke**.

> **Medical Disclaimer:** HealthPredict is an educational ML screening tool for informational purposes only. It does **not** provide a medical diagnosis, prognosis, or treatment plan. Always consult a qualified healthcare professional before making medical decisions.

---

## ✨ Key Features

- **Multi-Disease Screening Modules:**
  - **Type 2 Diabetes Risk** (Pima Indians Diabetes Database — 768 records, 8 features)
  - **Cardiovascular / Heart Disease Risk** (UCI Cleveland Heart Disease Dataset — 303 records, 13 features)
  - **Stroke Risk** (Healthcare Stroke Prediction Dataset — 5,110 records, 10 features)
- **Strict Input Validation & Guided UX:**
  - Pydantic-validated physiological bounds (rejects impossible values like negative age, BMI, or out-of-range cholesterol).
  - Plain-English medical tooltips for every field and a built-in **BMI Calculator** helper.
  - One-click **Load Low Risk / Moderate Risk / High Risk** sample profiles for instant testing and demos.
- **Explainable Predictions Dashboard:**
  - Interactive Plotly **risk gauge** with Low / Moderate / High risk tier badge and screening threshold marker.
  - **Local Feature Attribution Chart:** Two-sided interventional feature attribution (plus exact log-odds SHAP values for linear models) highlighting which indicators push risk **higher** or **lower** relative to the dataset baseline.
  - **Personalized, Non-Prescriptive Guidance** triggered by elevated risk factors (glucose, BP, cholesterol, BMI, smoking, exercise symptoms).
  - Downloadable **Text Summary (`.txt`)** and **Structured JSON (`.json`)** reports generated strictly in-memory.
- **Session Assessment History:**
  - Track and compare multiple screenings within the current browser session with a trend chart and CSV export.
  - **Privacy by default:** zero user health data is logged or stored on any server.
- **Transparent Model Performance Page:**
  - Side-by-side comparison of **Logistic Regression**, **Random Forest**, and **Gradient Boosting** with 5-fold stratified CV metrics, held-out test metrics, ROC curves, confusion matrices, and global feature importances.

---

## 📊 Model Evaluation Summary

All models were trained inside leak-free `scikit-learn` `Pipeline` objects (`SimpleImputer` + `StandardScaler` / `OneHotEncoder`). Model selection prioritized **Recall (Sensitivity)** alongside **ROC-AUC** using 5-fold stratified cross-validation to minimize false negatives in health screening:

`selection_score = 0.50 * CV ROC-AUC + 0.35 * CV Recall + 0.15 * CV F1`

| Disease Module | Dataset (n) | Selected Model | Threshold | CV ROC-AUC | Test ROC-AUC | Test Recall | Test Precision | Test F1 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Type 2 Diabetes** | 768 | **Random Forest** | 0.45 | 0.837 | **0.821** | **83.3%** | 59.2% | 0.692 |
| **Heart Disease** | 303 | **Logistic Regression** | 0.45 | 0.902 | **0.968** | **96.4%** | 81.8% | 0.885 |
| **Stroke Risk** | 5,110 | **Random Forest** | 0.45 | 0.833 | **0.833** | **82.0%** | 10.7% | 0.189 |

*Note on Stroke Risk:* Because positive stroke cases make up only **4.9%** of the dataset, the model uses balanced class weighting to achieve high screening sensitivity (82.0% recall). As a result, scores represent relative screening risk tiers rather than raw population incidence.

---

## 🏗️ Project Structure

```text
Disease-Risk-Prediction/
├── app.py                          # Main Streamlit web application
├── requirements.txt                # Python dependencies for local & Streamlit Cloud
├── .streamlit/
│   └── config.toml                 # Clinical teal/slate theme & server settings
├── ml/
│   ├── data/                       # Standardized public CSV datasets
│   │   ├── diabetes.csv
│   │   ├── heart.csv
│   │   └── stroke.csv
│   ├── artifacts/                  # Serialized sklearn pipelines & metrics metadata
│   │   ├── diabetes_model.joblib
│   │   ├── heart_model.joblib
│   │   ├── stroke_model.joblib
│   │   └── metadata.json
│   ├── download_data.py            # Reproducible dataset downloader & cleaner
│   └── train_models.py             # Multi-model training, CV, evaluation & export
├── src/
│   ├── schemas.py                  # Pydantic validation, labels, tooltips, option maps
│   ├── predictor.py                # Model loading, inference, local explainability, reports
│   ├── recommendations.py          # Personalized preventive guidance & medical disclaimer
│   ├── sample_profiles.py          # Low / Moderate / High risk demo profiles
│   ├── charts.py                   # Interactive Plotly gauges, SHAP bars, ROC & CM charts
│   └── ui_styles.py                # Calm, high-contrast, clinical CSS styling
├── tests/
│   └── test_app.py                 # Automated unit & Streamlit AppTest suite
├── healthpredict_project_handoff.md
└── README.md
```

---

## 🚀 Run Locally

### 1. Clone & install dependencies
```bash
git clone https://github.com/abhiksharma144-code/Disease-Risk-Prediction.git
cd Disease-Risk-Prediction
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. (Optional) Re-download datasets & retrain models
Pre-trained model artifacts are already included in `ml/artifacts/` for instant startup. To reproduce training from scratch:
```bash
python ml/download_data.py
python ml/train_models.py
```

### 3. Run automated tests
```bash
pytest -v
```

### 4. Launch the Streamlit app
```bash
streamlit run app.py
```

---

## ☁️ Deployment (Streamlit Community Cloud)

This repository is ready for one-click deployment on [Streamlit Community Cloud](https://share.streamlit.io/):
- **Repository:** `abhiksharma144-code/Disease-Risk-Prediction`
- **Branch:** `main`
- **Main file path:** `app.py`

---

## 🛠️ Tech Stack

- **Frontend / App Framework:** Streamlit, Plotly, Custom Clinical CSS
- **Machine Learning:** scikit-learn, pandas, numpy, joblib
- **Validation & Testing:** Pydantic v2, pytest, Streamlit AppTest

---

## ⚠️ Limitations & Ethical Considerations

- Datasets are historical, publicly available screening cohorts and may not reflect every demographic or modern clinical population (e.g., the Pima dataset focuses on adult women aged 21+).
- Clinical features like fluoroscopy vessel counts (`ca`), thalassemia test findings (`thal`), and exercise ST depression (`oldpeak`) require hospital testing and should not be guessed.
- Predictions are **not** a substitute for laboratory diagnostics (e.g., HbA1c, lipid panel, ECG) or professional medical advice.
