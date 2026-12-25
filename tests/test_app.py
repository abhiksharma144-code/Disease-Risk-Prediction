"""Automated tests for HealthPredict models, validation, explainability, and UI boot."""

from __future__ import annotations

import pytest

from src.predictor import format_report_text, load_all_metadata, predict_disease_risk
from src.sample_profiles import SAMPLE_PROFILES
from src.schemas import DISEASE_ORDER, validate_inputs


def test_metadata_contains_all_diseases() -> None:
    meta = load_all_metadata()
    for did in DISEASE_ORDER:
        assert did in meta["diseases"]
        d_meta = meta["diseases"][did]
        sel = d_meta["selected_model"]
        assert sel in d_meta["models"]
        assert d_meta["models"][sel]["test"]["roc_auc"] > 0.65
        assert d_meta["models"][sel]["test"]["recall"] > 0.45


@pytest.mark.parametrize("disease_id", DISEASE_ORDER)
def test_sample_profiles_predict_monotonically(disease_id: str) -> None:
    low = predict_disease_risk(disease_id, SAMPLE_PROFILES[disease_id]["Low Risk"]["values"])
    high = predict_disease_risk(disease_id, SAMPLE_PROFILES[disease_id]["High Risk"]["values"])

    assert 0.0 <= low["probability"] <= 1.0
    assert 0.0 <= high["probability"] <= 1.0
    assert high["probability"] > low["probability"], (
        f"Expected High Risk sample > Low Risk sample for {disease_id}: "
        f"{high['probability']} vs {low['probability']}"
    )
    assert len(high["contributions"]) >= 5
    assert len(high["recommendations"]) >= 1
    assert "Medical Disclaimer" in high["disclaimer"]
    report = format_report_text(high)
    assert "HealthPredict" in report


def test_validation_rejects_out_of_range_values() -> None:
    bad_diabetes = dict(SAMPLE_PROFILES["diabetes"]["Low Risk"]["values"])
    bad_diabetes["age"] = -5
    with pytest.raises(ValueError, match="Invalid input values"):
        validate_inputs("diabetes", bad_diabetes)

    bad_heart = dict(SAMPLE_PROFILES["heart"]["Low Risk"]["values"])
    bad_heart["chol"] = 9999
    with pytest.raises(ValueError, match="Invalid input values"):
        validate_inputs("heart", bad_heart)

    bad_stroke = dict(SAMPLE_PROFILES["stroke"]["Low Risk"]["values"])
    bad_stroke["bmi"] = 0.0
    with pytest.raises(ValueError, match="Invalid input values"):
        validate_inputs("stroke", bad_stroke)


def test_streamlit_app_boots_and_navigates_all_pages() -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception

    # Navigate to Risk Assessment and submit a prediction
    at.sidebar.radio[0].set_value("Risk Assessment").run()
    assert not at.exception
    assert len(at.button) > 0

    # Submit the default diabetes form
    submit_btn = [b for b in at.button if "Risk Assessment" in b.label][0]
    submit_btn.click().run()
    assert not at.exception

    # Navigate to Assessment History
    at.sidebar.radio[0].set_value("Assessment History").run()
    assert not at.exception

    # Navigate to Model Performance
    at.sidebar.radio[0].set_value("Model Performance").run()
    assert not at.exception


def test_pickle_mismatch_fallback_rebuilds_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    import joblib
    from src import predictor

    predictor.reset_model_cache()

    def _boom(_path: object) -> None:
        raise TypeError("cinit() takes exactly 4 positional arguments (3 given)")

    monkeypatch.setattr(joblib, "load", _boom)
    meta = predictor.load_all_metadata()
    for did in DISEASE_ORDER:
        assert did in meta["diseases"]
        res = predictor.predict_disease_risk(did, SAMPLE_PROFILES[did]["Low Risk"]["values"])
        assert 0.0 <= res["probability"] <= 1.0
    predictor.reset_model_cache()
