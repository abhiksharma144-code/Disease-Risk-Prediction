"""Model loading, validated inference, explainability, and reporting for HealthPredict."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.recommendations import MEDICAL_DISCLAIMER, generate_recommendations
from src.schemas import FEATURE_LABELS, format_feature_value, validate_inputs

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

# In-memory cache so we never repeatedly retrain if disk pickles mismatch runtime sklearn version
_RUNTIME_METADATA: dict[str, Any] | None = None
_RUNTIME_BUNDLES: dict[str, "ModelBundle"] = {}

RISK_COLORS: dict[str, dict[str, str]] = {
    "Low": {"hex": "#0F766E", "bg": "#CCFBF1", "border": "#5EEAD4", "text": "#115E59"},
    "Moderate": {"hex": "#D97706", "bg": "#FEF3C7", "border": "#FCD34D", "text": "#92400E"},
    "High": {"hex": "#BE123C", "bg": "#FFE4E6", "border": "#FDA4AF", "text": "#9F1239"},
}


@dataclass(frozen=True)
class ModelBundle:
    disease_id: str
    pipeline: Any
    metadata: dict[str, Any]


def _rebuild_models_in_memory() -> tuple[dict[str, Any], dict[str, ModelBundle]]:
    """Deterministically retrain models from committed ml/data CSVs using current sklearn."""
    global _RUNTIME_METADATA, _RUNTIME_BUNDLES
    from ml.train_models import train_all_in_memory

    logger.warning(
        "Rebuilding HealthPredict models in memory for scikit-learn %s.", sklearn.__version__
    )
    pipelines, metadata = train_all_in_memory()
    bundles: dict[str, ModelBundle] = {}
    for did, d_meta in metadata["diseases"].items():
        bundles[did] = ModelBundle(disease_id=did, pipeline=pipelines[did], metadata=d_meta)

    _RUNTIME_METADATA = metadata
    _RUNTIME_BUNDLES = bundles
    return metadata, bundles


def _ensure_artifacts_loaded() -> tuple[dict[str, Any], dict[str, ModelBundle]]:
    """Load serialized artifacts if compatible with runtime sklearn; otherwise rebuild in memory."""
    global _RUNTIME_METADATA, _RUNTIME_BUNDLES
    if _RUNTIME_METADATA is not None and _RUNTIME_BUNDLES:
        return _RUNTIME_METADATA, _RUNTIME_BUNDLES

    if not METADATA_PATH.exists():
        return _rebuild_models_in_memory()

    try:
        with METADATA_PATH.open("r", encoding="utf-8") as fh:
            metadata = json.load(fh)

        saved_ver = metadata.get("sklearn_version")
        if saved_ver is not None and saved_ver != sklearn.__version__:
            logger.warning(
                "Artifact sklearn version mismatch (saved=%s, runtime=%s); rebuilding.",
                saved_ver,
                sklearn.__version__,
            )
            return _rebuild_models_in_memory()

        diseases = metadata.get("diseases", {})
        if not diseases:
            return _rebuild_models_in_memory()

        bundles: dict[str, ModelBundle] = {}
        for did, d_meta in diseases.items():
            model_path = ARTIFACTS_DIR / d_meta["model_file"]
            if not model_path.exists():
                return _rebuild_models_in_memory()
            pipeline = joblib.load(model_path)
            bundles[did] = ModelBundle(disease_id=did, pipeline=pipeline, metadata=d_meta)

        _RUNTIME_METADATA = metadata
        _RUNTIME_BUNDLES = bundles
        return metadata, bundles
    except Exception as exc:
        logger.warning("Failed loading serialized artifacts (%s); rebuilding in memory.", exc)
        return _rebuild_models_in_memory()


def load_all_metadata() -> dict[str, Any]:
    metadata, _ = _ensure_artifacts_loaded()
    return metadata


def load_model_bundle(disease_id: str) -> ModelBundle:
    _, bundles = _ensure_artifacts_loaded()
    if disease_id not in bundles:
        raise KeyError(f"Disease model '{disease_id}' not found in loaded bundles.")
    return bundles[disease_id]


def reset_model_cache() -> None:
    """Clear in-memory model caches (useful for testing)."""
    global _RUNTIME_METADATA, _RUNTIME_BUNDLES
    _RUNTIME_METADATA = None
    _RUNTIME_BUNDLES = {}


def classify_risk_tier(probability: float, risk_bands: dict[str, float]) -> str:
    if probability < float(risk_bands.get("low_max", 0.33)):
        return "Low"
    if probability >= float(risk_bands.get("high_min", 0.62)):
        return "High"
    return "Moderate"


def _compute_local_contributions(
    pipeline: Any,
    user_row: dict[str, Any],
    baseline_row: dict[str, Any],
    features: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
    prob_user: float,
    prob_baseline: float,
) -> list[dict[str, Any]]:
    """Compute faithful local feature attributions (percentage-point impact).

    Uses exact two-sided interventional Shapley approximation:
      impact_i = 0.5 * [(f(x) - f(x_{-i}, b_i)) + (f(b_{-i}, x_i) - f(b))]
    For linear models, sign and magnitude also align closely with exact log-odds SHAP values.
    """
    rows: list[dict[str, Any]] = []
    index_map: list[tuple[str, int, int]] = []

    for feat in features:
        # Variant 1: user profile with feature i replaced by baseline
        v_remove = dict(user_row)
        v_remove[feat] = baseline_row[feat]
        idx_remove = len(rows)
        rows.append(v_remove)

        # Variant 2: baseline profile with feature i replaced by user value
        v_add = dict(baseline_row)
        v_add[feat] = user_row[feat]
        idx_add = len(rows)
        rows.append(v_add)

        index_map.append((feat, idx_remove, idx_add))

    batch_df = pd.DataFrame(rows, columns=features)
    batch_probs = pipeline.predict_proba(batch_df)[:, 1]

    # Exact linear log-odds attribution when classifier exposes coef_
    clf = pipeline.named_steps.get("classifier")
    pre = pipeline.named_steps.get("preprocessor")
    linear_log_odds: dict[str, float] | None = None
    if hasattr(clf, "coef_") and pre is not None:
        user_df = pd.DataFrame([user_row], columns=features)
        base_df = pd.DataFrame([baseline_row], columns=features)
        x_u = np.asarray(pre.transform(user_df), dtype=float)[0]
        x_b = np.asarray(pre.transform(base_df), dtype=float)[0]
        coefs = np.asarray(clf.coef_[0], dtype=float)
        enc_names = list(pre.get_feature_names_out())
        agg: dict[str, float] = {f: 0.0 for f in features}
        for name, contrib in zip(enc_names, coefs * (x_u - x_b)):
            clean_name = name.split("__", 1)[-1]
            matched = None
            if clean_name in agg:
                matched = clean_name
            else:
                for cf in sorted(categorical_features, key=len, reverse=True):
                    if clean_name.startswith(f"{cf}_"):
                        matched = cf
                        break
            if matched is not None:
                agg[matched] += float(contrib)
        linear_log_odds = agg

    contributions: list[dict[str, Any]] = []
    for feat, idx_remove, idx_add in index_map:
        marginal_remove = prob_user - float(batch_probs[idx_remove])
        marginal_add = float(batch_probs[idx_add]) - prob_baseline
        pp_impact = 0.5 * (marginal_remove + marginal_add) * 100.0

        log_odds_val = linear_log_odds[feat] if linear_log_odds is not None else None
        is_numeric = feat in numeric_features

        contributions.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "user_value": format_feature_value(feat, user_row[feat]),
                "baseline_value": format_feature_value(feat, baseline_row[feat]),
                "raw_user_value": user_row[feat],
                "is_numeric": is_numeric,
                "impact_pp": round(pp_impact, 2),
                "abs_impact_pp": round(abs(pp_impact), 2),
                "log_odds_impact": round(log_odds_val, 4) if log_odds_val is not None else None,
                "direction": "increases" if pp_impact > 0.15 else ("reduces" if pp_impact < -0.15 else "neutral"),
            }
        )

    contributions.sort(key=lambda item: item["abs_impact_pp"], reverse=True)
    return contributions


def predict_disease_risk(disease_id: str, raw_inputs: dict[str, Any]) -> dict[str, Any]:
    """Validate inputs, run ML inference, compute explanations and guidance."""
    clean_inputs = validate_inputs(disease_id, raw_inputs)
    bundle = load_model_bundle(disease_id)
    meta = bundle.metadata
    features: list[str] = meta["features"]

    user_row = {f: clean_inputs[f] for f in features}
    baseline_row = {f: meta["baseline_profile"][f] for f in features}

    user_df = pd.DataFrame([user_row], columns=features)
    base_df = pd.DataFrame([baseline_row], columns=features)

    prob_user = float(bundle.pipeline.predict_proba(user_df)[0, 1])
    prob_base = float(bundle.pipeline.predict_proba(base_df)[0, 1])
    risk_tier = classify_risk_tier(prob_user, meta["risk_bands"])

    contributions = _compute_local_contributions(
        pipeline=bundle.pipeline,
        user_row=user_row,
        baseline_row=baseline_row,
        features=features,
        numeric_features=meta["numeric_features"],
        categorical_features=meta["categorical_features"],
        prob_user=prob_user,
        prob_baseline=prob_base,
    )

    top_risk_factors = [c for c in contributions if c["direction"] == "increases"][:5]
    top_protective = [c for c in contributions if c["direction"] == "reduces"][:5]

    recs = generate_recommendations(
        disease_id=disease_id,
        inputs=clean_inputs,
        risk_tier=risk_tier,
        top_risk_factors=top_risk_factors,
    )

    selected_model = meta["selected_model"]
    test_metrics = meta["models"][selected_model]["test"]

    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "disease_id": disease_id,
        "disease_name": meta["name"],
        "model_name": selected_model,
        "model_metrics": test_metrics,
        "probability": round(prob_user, 4),
        "probability_pct": round(prob_user * 100.0, 1),
        "baseline_probability_pct": round(prob_base * 100.0, 1),
        "threshold_pct": round(float(meta["threshold"]) * 100.0, 1),
        "risk_bands": meta["risk_bands"],
        "risk_tier": risk_tier,
        "risk_style": RISK_COLORS[risk_tier],
        "screen_positive": bool(prob_user >= float(meta["threshold"])),
        "contributions": contributions,
        "top_risk_factors": top_risk_factors,
        "top_protective_factors": top_protective,
        "recommendations": recs,
        "inputs": clean_inputs,
        "disclaimer": MEDICAL_DISCLAIMER,
    }


def format_report_text(result: dict[str, Any]) -> str:
    """Create a plain-text downloadable screening report."""
    lines = [
        "============================================================",
        "HealthPredict — Disease Risk Screening Summary",
        "============================================================",
        f"Date (UTC):       {result['timestamp']}",
        f"Assessment:       {result['disease_name']}",
        f"Selected Model:   {result['model_name']}",
        f"Risk Score:       {result['probability_pct']:.1f}%",
        f"Risk Tier:        {result['risk_tier']}",
        f"Baseline Score:   {result['baseline_probability_pct']:.1f}%",
        f"Screen Threshold: {result['threshold_pct']:.1f}%",
        "",
        "Top Contributing Factors:",
    ]
    for c in result["contributions"][:6]:
        sign = "+" if c["impact_pp"] >= 0 else ""
        lines.append(
            f"  - {c['label']}: {c['user_value']} (baseline: {c['baseline_value']}) -> {sign}{c['impact_pp']:.1f} pp"
        )
    lines.extend(["", "Suggested Preventive Next Steps:"])
    for r in result["recommendations"]:
        lines.append(f"  - [{r['category']}] {r['title']}: {r['detail']}")
    lines.extend(["", result["disclaimer"]])
    return "\n".join(lines)
