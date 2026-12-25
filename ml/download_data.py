"""Download and verify canonical public datasets for HealthPredict."""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _fetch_text(urls: list[str], timeout: int = 20) -> str:
    last_err: Exception | None = None
    for url in urls:
        try:
            logger.info("Downloading %s", url)
            req = Request(url, headers={"User-Agent": "HealthPredict/1.0"})
            with urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8")
        except Exception as exc:  # pragma: no cover - network fallback
            logger.warning("Failed %s: %s", url, exc)
            last_err = exc
    raise RuntimeError(f"All download URLs failed: {urls}") from last_err


def download_diabetes() -> Path:
    """Download Pima Indians Diabetes dataset and save standardized CSV."""
    out_path = DATA_DIR / "diabetes.csv"
    urls = [
        "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
        "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv",
    ]
    text = _fetch_text(urls)
    first_line = text.strip().splitlines()[0]
    from io import StringIO

    if any(ch.isalpha() for ch in first_line):
        df = pd.read_csv(StringIO(text))
        df.columns = [
            "pregnancies",
            "glucose",
            "blood_pressure",
            "skin_thickness",
            "insulin",
            "bmi",
            "diabetes_pedigree",
            "age",
            "target",
        ]
    else:
        cols = [
            "pregnancies",
            "glucose",
            "blood_pressure",
            "skin_thickness",
            "insulin",
            "bmi",
            "diabetes_pedigree",
            "age",
            "target",
        ]
        df = pd.read_csv(StringIO(text), header=None, names=cols)

    # Zero values are physiologically impossible for these measurements
    zero_as_nan = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
    for col in zero_as_nan:
        df[col] = df[col].replace(0, np.nan)

    df["target"] = df["target"].astype(int)
    df.to_csv(out_path, index=False)
    logger.info("Saved diabetes dataset: %s (%d rows)", out_path, len(df))
    return out_path


def download_heart() -> Path:
    """Download UCI Cleveland Heart Disease dataset and save standardized CSV."""
    out_path = DATA_DIR / "heart.csv"
    urls = [
        "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
        "https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/heart-disease.csv",
    ]
    text = _fetch_text(urls)
    from io import StringIO

    first_line = text.strip().splitlines()[0]
    if "age" in first_line.lower():
        df = pd.read_csv(StringIO(text), na_values=["?"])
        # Mirror heart-disease.csv already has clean column names & inverted target in some versions
        # Verify whether it's the UCI Cleveland processed schema
        df = df.rename(columns={"num": "target"})
        df["target"] = (pd.to_numeric(df["target"], errors="coerce") > 0).astype(int)
    else:
        cols = [
            "age",
            "sex",
            "cp",
            "trestbps",
            "chol",
            "fbs",
            "restecg",
            "thalach",
            "exang",
            "oldpeak",
            "slope",
            "ca",
            "thal",
            "target",
        ]
        df = pd.read_csv(StringIO(text), header=None, names=cols, na_values=["?"])
        # Standardize UCI Cleveland encodings to 0-indexed categorical codes
        df["cp"] = df["cp"].map({1: 0, 2: 1, 3: 2, 4: 3})
        df["slope"] = df["slope"].map({1: 0, 2: 1, 3: 2})
        df["thal"] = df["thal"].map({3: 1, 6: 2, 7: 3})
        df["target"] = (pd.to_numeric(df["target"], errors="coerce") > 0).astype(int)

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["target"])
    df["target"] = df["target"].astype(int)
    df.to_csv(out_path, index=False)
    logger.info("Saved heart dataset: %s (%d rows)", out_path, len(df))
    return out_path


def download_stroke() -> Path:
    """Download Healthcare Stroke Prediction dataset and save standardized CSV."""
    out_path = DATA_DIR / "stroke.csv"
    urls = [
        "https://raw.githubusercontent.com/Saikrishna-89/STROKE-PREDICTION/main/healthcare-dataset-stroke-data.csv",
        "https://raw.githubusercontent.com/chandanverma07/DataSets/master/healthcare-dataset-stroke-data.csv",
        "https://raw.githubusercontent.com/georgemelrose/Patient-Level-Stroke-Prediction-Models/main/healthcare-dataset-stroke-data.csv",
    ]
    text = _fetch_text(urls)
    from io import StringIO

    df = pd.read_csv(StringIO(text), na_values=["N/A", "NA", ""])
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    df = df.rename(columns={"stroke": "target", "Residence_type": "residence_type"})
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    df["avg_glucose_level"] = pd.to_numeric(df["avg_glucose_level"], errors="coerce")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["hypertension"] = pd.to_numeric(df["hypertension"], errors="coerce").fillna(0).astype(int)
    df["heart_disease"] = pd.to_numeric(df["heart_disease"], errors="coerce").fillna(0).astype(int)
    df["target"] = pd.to_numeric(df["target"], errors="coerce").astype(int)

    # Filter extreme rare "Other" gender if only 1 row? Keep it and handle gracefully via OneHotEncoder(handle_unknown='ignore')
    df.to_csv(out_path, index=False)
    logger.info("Saved stroke dataset: %s (%d rows)", out_path, len(df))
    return out_path


def main() -> None:
    download_diabetes()
    download_heart()
    download_stroke()
    logger.info("All datasets downloaded successfully.")


if __name__ == "__main__":
    main()
