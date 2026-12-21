"""Stage 6 of the final project: predictions of the saved model for a new file or one record.

New data goes through the same ``prepare()`` as the training data and then through the
saved pipeline, which holds everything learned from the training set. There is no
second copy of the cleaning code here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src import config, prepare

PREDICTION_COLUMN = "predicted_price_kzt"


def load_model(path: Path = config.MODEL_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python pipeline.py run-all --skip-scrape` first")
    return joblib.load(path)


def predict_frame(raw: pd.DataFrame, bundle: dict[str, Any] | None = None) -> pd.DataFrame:
    """Return ``raw`` with a prediction column (price in KZT, rounded to 100)."""
    bundle = bundle or load_model()
    data = prepare.prepare(raw)
    predictions = bundle["pipeline"].predict(data[bundle["features"]])
    return raw.reset_index(drop=True).assign(**{PREDICTION_COLUMN: predictions.round(-2)})


def predict_file(in_path: Path, out_path: Path = config.PREDICTIONS_PATH) -> pd.DataFrame:
    """Predict for a CSV in the raw scraped format (the price column may be absent)."""
    if not in_path.exists():
        raise FileNotFoundError(f"input file {in_path} not found")
    result = predict_frame(pd.read_csv(in_path, dtype={"product_id": "string"}))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    return result


def parse_record(pairs: list[str]) -> pd.DataFrame:
    """``["brand=Midea", "room_area_m2=35"]`` -> a one-row DataFrame in the raw format."""
    record = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"'{pair}' is not in the form column=value")
        key, value = pair.split("=", 1)
        key = key.strip()
        if key not in config.ALL_COLUMNS:
            raise ValueError(f"unknown column '{key}'. Use the raw CSV column names, e.g. "
                             "brand, name, room_area_m2, cooling_capacity_btu, inverter, wifi, "
                             "energy_efficiency_class, noise_level_db, refrigerant")
        record[key] = value.strip()
    return pd.DataFrame([record])
