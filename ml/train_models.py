"""Train, evaluate, compare, and export ML pipelines for HealthPredict.

Models trained for each disease:
- Logistic Regression (with StandardScaler + OneHotEncoder)
- Random Forest Classifier
- Gradient Boosting Classifier

Selection criterion prioritizes Recall (Sensitivity) balanced with ROC-AUC
to minimize false negatives in health screening applications.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


DISEASE_CONFIGS: dict[str, dict[str, Any]] = {
    "diabetes": {
        "name": "Type 2 Diabetes",
        "data_file": "diabetes.csv",
        "dataset_source": "Pima Indians Diabetes Database (NIDDK / UCI)",
        "numeric_features": [
            "pregnancies",
            "glucose",
            "blood_pressure",
            "skin_thickness",
            "insulin",
            "bmi",
            "diabetes_pedigree",
            "age",
        ],
        "categorical_features": [],
        "class_weight": "balanced",
        "default_threshold": 0.45,
        "risk_bands": {"low_max": 0.33, "high_min": 0.62},
    },
    "heart": {
        "name": "Cardiovascular / Heart Disease",
        "data_file": "heart.csv",
        "dataset_source": "UCI Heart Disease Dataset (Cleveland Clinic)",
        "numeric_features": ["age", "trestbps", "chol", "thalach", "oldpeak"],
        "categorical_features": ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"],
        "class_weight": "balanced",
        "default_threshold": 0.45,
        "risk_bands": {"low_max": 0.33, "high_min": 0.62},
    },
    "stroke": {
        "name": "Stroke Risk",
        "data_file": "stroke.csv",
        "dataset_source": "Healthcare Stroke Prediction Dataset",
        "numeric_features": ["age", "avg_glucose_level", "bmi"],
        "categorical_features": [
            "gender",
            "hypertension",
            "heart_disease",
            "ever_married",
            "work_type",
            "residence_type",
            "smoking_status",
        ],
        "class_weight": "balanced",
        "default_threshold": 0.45,
        "risk_bands": {"low_max": 0.33, "high_min": 0.62},
    },
}


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_features:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_features))

    if categorical_features:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_candidates(class_weight: str | None) -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1500,
            C=0.5,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=6,
            min_samples_leaf=4,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=8,
            subsample=0.85,
            random_state=RANDOM_STATE,
        ),
    }


def _compute_baseline_profile(
    X_train: pd.DataFrame, numeric_features: list[str], categorical_features: list[str]
) -> dict[str, Any]:
    baseline: dict[str, Any] = {}
    for col in numeric_features:
        baseline[col] = float(pd.to_numeric(X_train[col], errors="coerce").median())
    for col in categorical_features:
        mode_series = X_train[col].mode(dropna=True)
        val = mode_series.iloc[0] if not mode_series.empty else None
        if isinstance(val, (np.integer,)):
            baseline[col] = int(val)
        elif isinstance(val, (np.floating,)):
            baseline[col] = float(val) if not np.isnan(val) else 0
        else:
            baseline[col] = val
    return baseline


def _compute_feature_stats(
    X_train: pd.DataFrame, numeric_features: list[str]
) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for col in numeric_features:
        s = pd.to_numeric(X_train[col], errors="coerce").dropna()
        stats[col] = {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "median": round(float(s.median()), 4),
            "p10": round(float(s.quantile(0.10)), 4),
            "p90": round(float(s.quantile(0.90)), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        }
    return stats


def _downsample_roc(fpr: np.ndarray, tpr: np.ndarray, max_points: int = 80) -> dict[str, list[float]]:
    if len(fpr) > max_points:
        idx = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
        fpr = fpr[idx]
        tpr = tpr[idx]
    return {
        "fpr": [round(float(x), 4) for x in fpr],
        "tpr": [round(float(y), 4) for y in tpr],
    }


def _extract_global_importances(
    pipeline: Pipeline, numeric_features: list[str], categorical_features: list[str]
) -> list[dict[str, Any]]:
    pre: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    names = list(pre.get_feature_names_out())

    if hasattr(clf, "feature_importances_"):
        raw_imp = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw_imp = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        return []

    # Aggregate back to original input feature name
    orig_features = numeric_features + categorical_features
    agg: dict[str, float] = {f: 0.0 for f in orig_features}
    for enc_name, score in zip(names, raw_imp):
        clean_name = enc_name.split("__", 1)[-1]
        matched = None
        if clean_name in agg:
            matched = clean_name
        else:
            # Match longest prefix for one-hot encoded feature names
            for feat in sorted(categorical_features, key=len, reverse=True):
                if clean_name.startswith(f"{feat}_"):
                    matched = feat
                    break
        if matched is not None:
            agg[matched] += float(score)

    total = sum(agg.values()) or 1.0
    ranked = sorted(
        [{"feature": k, "importance": round(v / total, 4)} for k, v in agg.items()],
        key=lambda item: item["importance"],
        reverse=True,
    )
    return ranked


def train_disease_in_memory(disease_id: str, cfg: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Train a disease pipeline and return (best_pipeline, metadata_dict) without writing disk."""
    data_path = DATA_DIR / cfg["data_file"]
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}. Run ml/download_data.py first.")

    df = pd.read_csv(data_path)
    num_feats: list[str] = cfg["numeric_features"]
    cat_feats: list[str] = cfg["categorical_features"]
    all_feats = num_feats + cat_feats

    X = df[all_feats].copy()
    y = df["target"].astype(int).copy()

    for col in cat_feats:
        if X[col].dtype == object:
            X[col] = X[col].fillna(X[col].mode().iloc[0]).astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidates(cfg["class_weight"])
    threshold = float(cfg["default_threshold"])

    model_results: dict[str, dict[str, Any]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for model_name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(num_feats, cat_feats)),
                ("classifier", estimator),
            ]
        )

        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["roc_auc", "recall", "precision", "f1", "accuracy"],
            n_jobs=1,
        )

        pipe.fit(X_train, y_train)
        fitted_pipelines[model_name] = pipe

        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)

        auc = float(roc_auc_score(y_test, y_proba))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        acc = float(accuracy_score(y_test, y_pred))
        brier = float(brier_score_loss(y_test, y_proba))
        cm = confusion_matrix(y_test, y_pred).tolist()
        fpr, tpr, _ = roc_curve(y_test, y_proba)

        cv_auc = float(np.mean(cv_scores["test_roc_auc"]))
        cv_rec = float(np.mean(cv_scores["test_recall"]))
        cv_f1 = float(np.mean(cv_scores["test_f1"]))
        selection_score = 0.50 * cv_auc + 0.35 * cv_rec + 0.15 * cv_f1

        if rec == 0.0:
            selection_score -= 0.50

        model_results[model_name] = {
            "cv": {
                "roc_auc": round(cv_auc, 4),
                "recall": round(cv_rec, 4),
                "precision": round(float(np.mean(cv_scores["test_precision"])), 4),
                "f1": round(cv_f1, 4),
                "accuracy": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            },
            "test": {
                "roc_auc": round(auc, 4),
                "recall": round(rec, 4),
                "precision": round(prec, 4),
                "f1": round(f1, 4),
                "accuracy": round(acc, 4),
                "brier_score": round(brier, 4),
            },
            "confusion_matrix": cm,
            "roc_curve": _downsample_roc(fpr, tpr),
            "selection_score": round(selection_score, 4),
            "threshold_used": threshold,
        }
        logger.info(
            "[%s] %s | CV AUC=%.3f Rec=%.3f | Test AUC=%.3f Rec=%.3f Prec=%.3f F1=%.3f | Score=%.3f",
            disease_id,
            model_name,
            cv_auc,
            cv_rec,
            auc,
            rec,
            prec,
            f1,
            selection_score,
        )

    best_name = max(model_results.keys(), key=lambda m: model_results[m]["selection_score"])
    best_pipe = fitted_pipelines[best_name]

    baseline_profile = _compute_baseline_profile(X_train, num_feats, cat_feats)
    baseline_proba = float(best_pipe.predict_proba(pd.DataFrame([baseline_profile]))[0, 1])

    bg_df = X_train.copy()
    bg_df["_y"] = y_train.values
    bg_sample_parts = []
    for cls_val in [0, 1]:
        part = bg_df[bg_df["_y"] == cls_val]
        n_take = min(len(part), 30)
        if n_take > 0:
            bg_sample_parts.append(part.sample(n=n_take, random_state=RANDOM_STATE))
    bg_sample = pd.concat(bg_sample_parts, axis=0).drop(columns=["_y"])
    bg_mean_proba = float(best_pipe.predict_proba(bg_sample)[:, 1].mean())

    global_importances = _extract_global_importances(best_pipe, num_feats, cat_feats)
    feature_stats = _compute_feature_stats(X_train, num_feats)

    d_meta = {
        "disease_id": disease_id,
        "name": cfg["name"],
        "dataset_source": cfg["dataset_source"],
        "n_samples": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "positive_rate": round(float(y.mean()), 4),
        "positive_count": int(y.sum()),
        "negative_count": int((1 - y).sum()),
        "features": all_feats,
        "numeric_features": num_feats,
        "categorical_features": cat_feats,
        "selected_model": best_name,
        "model_file": f"{disease_id}_model.joblib",
        "threshold": threshold,
        "risk_bands": cfg["risk_bands"],
        "baseline_profile": baseline_profile,
        "baseline_probability": round(baseline_proba, 4),
        "reference_mean_probability": round(bg_mean_proba, 4),
        "class_weight_strategy": cfg["class_weight"] or "none",
        "feature_stats": feature_stats,
        "global_importances": global_importances,
        "models": model_results,
    }
    return best_pipe, d_meta


def train_disease(disease_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
    best_pipe, d_meta = train_disease_in_memory(disease_id, cfg)
    model_path = ARTIFACTS_DIR / f"{disease_id}_model.joblib"
    joblib.dump(best_pipe, model_path)
    logger.info(
        "Selected best model for '%s': %s -> saved %s",
        disease_id,
        d_meta["selected_model"],
        model_path.name,
    )
    return d_meta


def train_all_in_memory() -> tuple[dict[str, Any], dict[str, Any]]:
    """Train all disease pipelines in memory and return (pipelines_dict, metadata_dict)."""
    metadata: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "selection_policy": "0.50 * CV ROC-AUC + 0.35 * CV Recall + 0.15 * CV F1",
        "diseases": {},
    }
    pipelines: dict[str, Any] = {}
    for disease_id, cfg in DISEASE_CONFIGS.items():
        pipe, d_meta = train_disease_in_memory(disease_id, cfg)
        pipelines[disease_id] = pipe
        metadata["diseases"][disease_id] = d_meta
    return pipelines, metadata


def main() -> None:
    metadata: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "selection_policy": "0.50 * CV ROC-AUC + 0.35 * CV Recall + 0.15 * CV F1",
        "diseases": {},
    }

    for disease_id, cfg in DISEASE_CONFIGS.items():
        metadata["diseases"][disease_id] = train_disease(disease_id, cfg)

    meta_path = ARTIFACTS_DIR / "metadata.json"
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    logger.info("Saved training metadata to %s", meta_path)


if __name__ == "__main__":
    main()
