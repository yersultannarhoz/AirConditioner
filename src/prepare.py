"""Stage 2 of the final project: fix types and values, create features.

Two functions, both deterministic (they never learn a statistic from the data):

* ``clean_rows(raw)``  training table only: removes duplicates, rows without a price and
  out-of-scope products. It needs the price, so it is never used for new records.
* ``prepare(raw)``     every table, including one record typed by hand: converts types,
  repairs wrong units, turns impossible values into NaN and adds new features.
  Each rule looks at one row at a time, so a row gets the same result alone or in a table.

Everything that learns from data (imputation, capping limits, encoding, scaling) is in the
scikit-learn pipeline of ``src/model.py`` and is fitted on the training set only.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src import preprocessing as rules

# Market rule of thumb: 1 kW of cooling per 10 m² = 3,412 BTU/h per 10 m² ≈ 341 BTU/h per m².
# A fixed constant (not a median of the data), used only when the capacity is missing or wrong.
BTU_PER_M2 = 341

NUMERIC_RAW_COLUMNS = [
    "price_kzt", "rating", "reviews_count", "sellers_count", "cooling_capacity_btu", "room_area_m2",
    "cooling_power_w", "heating_power_w", "cooling_consumption_w", "heating_consumption_w",
    "noise_level_db", "min_operating_temp_c", "max_operating_temp_c", "warranty_months",
]
BOOLEAN_RAW_COLUMNS = ["inverter", "wifi", "heating_supported", "dehumidification", "installation_kit"]
YES = {"true", "yes", "1", "да", "1.0"}
NO = {"false", "no", "0", "нет", "0.0"}


class MissingColumnsError(ValueError):
    """Raised when the input does not have the columns a prediction needs."""


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------
def check_columns(frame: pd.DataFrame, required: list[str] = config.REQUIRED_COLUMNS) -> None:
    """Fail with a short, clear message if a required column or value is missing."""
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise MissingColumnsError(
            f"missing required column(s): {', '.join(missing)}. "
            f"Required: {', '.join(required)}; every other column is optional."
        )
    for column in required:
        empty = frame[column].isna() | frame[column].astype(str).str.strip().eq("")
        if empty.any():
            rows = ", ".join(str(i) for i in frame.index[empty][:10])
            raise MissingColumnsError(f"column '{column}' is empty in row(s): {rows}")
    area = pd.to_numeric(frame["room_area_m2"], errors="coerce")
    if area.isna().any() or (area <= 0).any():
        rows = ", ".join(str(i) for i in frame.index[area.isna() | (area <= 0)][:10])
        raise MissingColumnsError(f"room_area_m2 must be a positive number (row(s): {rows})")


# ---------------------------------------------------------------------------
# Training table only
# ---------------------------------------------------------------------------
def clean_rows(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove rows that cannot be used for training; return the table and the counts."""
    frame = raw.copy()
    frame["price_kzt"] = pd.to_numeric(frame["price_kzt"], errors="coerce")
    removed = {
        "exact duplicates": int(frame.duplicated().sum()),
    }
    frame = frame.drop_duplicates()
    removed["duplicate product_id"] = int(frame["product_id"].duplicated().sum())
    frame = frame.drop_duplicates("product_id")
    checks = {
        "no price": frame["price_kzt"].isna(),
        "out of scope (cold-room units)": frame["brand"].isin(rules.OUT_OF_SCOPE_BRANDS),
        f"price below {rules.MIN_PLAUSIBLE_PRICE_KZT:,} KZT": frame["price_kzt"] < rules.MIN_PLAUSIBLE_PRICE_KZT,
    }
    drop = pd.Series(False, index=frame.index)
    for reason, mask in checks.items():
        removed[reason] = int((mask & ~drop).sum())
        drop |= mask
    return frame[~drop].reset_index(drop=True), removed


# ---------------------------------------------------------------------------
# Every table
# ---------------------------------------------------------------------------
def to_yes_no(series: pd.Series) -> pd.Series:
    """True/False, yes/no, 1/0 (any case) -> "yes" / "no"; anything else -> NaN."""
    text = series.astype("string").str.strip().str.lower()
    return pd.Series(np.select([text.isin(YES), text.isin(NO)], ["yes", "no"], None),
                     index=series.index, dtype="object")


def safe_specifications(value: Any) -> str:
    """A JSON object as text; anything that is not one becomes "{}"."""
    if isinstance(value, str):
        try:
            if isinstance(json.loads(value), dict):
                return value
        except ValueError:
            pass
    return "{}"


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Return ``raw`` with fixed types and values and with the model features added."""
    check_columns(raw)
    frame = raw.copy().reset_index(drop=True)
    for column in config.ALL_COLUMNS:          # optional columns may be absent in a new record
        if column not in frame:
            frame[column] = np.nan

    # 1. Types: text -> numbers, booleans -> "yes"/"no", empty text -> NaN.
    for column in NUMERIC_RAW_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in BOOLEAN_RAW_COLUMNS:
        frame[column] = to_yes_no(frame[column])
    for column in ["name", "brand", "energy_efficiency_class", "refrigerant", "country_of_origin", "color"]:
        frame[column] = frame[column].astype("string").str.strip().replace("", pd.NA).astype("object")
    frame["name"] = frame["name"].fillna("")
    frame["raw_specifications"] = frame["raw_specifications"].map(safe_specifications)

    # 2. Wrong units and impossible values (Week 13 rules, constants only).
    log: list = []
    frame = rules.clean_capacity(frame, log)
    frame["cooling_capacity_btu"] = rules.capacity_from_area(frame, BTU_PER_M2)
    frame = rules.clean_power(frame, log, BTU_PER_M2)
    frame = rules.clean_noise_and_temperatures(frame, log)
    frame = rules.clean_categories(frame, log)            # refrigerant groups, color_group
    frame = rules.extract_spec_features(frame, log)       # pipe length, unit weight, functions

    # Inverter written in the product name when the specification is missing.
    from_name = np.select([frame["name"].str.contains(rules.INVERTER_IN_NAME),
                           frame["name"].str.contains(rules.ON_OFF_IN_NAME)], ["yes", "no"], None)
    frame["inverter"] = frame["inverter"].fillna(pd.Series(from_name, index=frame.index))

    # 3. New features.
    capacity_w = frame["cooling_capacity_btu"] * rules.WATTS_PER_BTU
    country = frame["country_of_origin"]
    frame["eer"] = (capacity_w / frame["cooling_consumption_w"]).round(2)
    frame["energy_class_rank"] = frame["energy_efficiency_class"].map(rules.ENERGY_CLASS_RANK).astype(float)
    frame["low_temp_heating"] = (frame["heating_supported"].eq("yes")
                                 & frame["min_operating_temp_c"].le(rules.LOW_TEMP_THRESHOLD_C)).astype(int)
    frame["kit_in_name"] = frame["name"].str.contains(rules.INSTALLATION_KIT_IN_NAME).astype(int)
    frame["gift_in_name"] = frame["name"].str.contains(rules.GIFT_IN_NAME).astype(int)
    frame["country_group"] = np.select([country.eq("Китай"), country.isna()], ["china", "unknown"], "other")

    # One marker for "missing" in text columns: NaN (the imputer may not treat None as missing).
    for column in config.CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype(object).where(frame[column].notna(), np.nan)
    return frame
