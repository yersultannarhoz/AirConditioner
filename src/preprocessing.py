"""Week 13 preprocessing: outliers, missing values, categorical data and new features.

The raw CSV is never changed. :func:`preprocess` reads the typed analysis view
from :mod:`src.eda`, applies the steps below in the order of the lecture
("fix types and values -> missing values -> outliers flagged -> validate") and
returns a clean table plus a log of every change:

1. ``drop_rows`` / ``drop_columns``        out-of-scope rows, empty and constant columns
2. ``clean_*``                             wrong units are rescaled, impossible values -> NaN
3. ``extract_spec_features``               extra numbers from ``raw_specifications``
4. ``impute``                              drop / zero / mean / median / default, with indicators
5. ``add_features``                        new features from existing columns
6. ``flag_price_outliers``                 IQR rule on log(price), rows are kept
7. ``encode``                              ordinal + one-hot encoding -> numeric model table

Statistics used for imputation (medians, means, modes) come from the whole
dataset. That is fine for this descriptive processed table; in Week 14 the same
steps are refitted inside a scikit-learn pipeline on the training split only.
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

from src import eda

# ---------------------------------------------------------------------------
# Physical constants and plausibility limits
# ---------------------------------------------------------------------------
WATTS_PER_BTU = 0.29307107           # 1 BTU/h = 0.293 W
BTU_PER_WATT = 1 / WATTS_PER_BTU     # 1 W = 3.412 BTU/h

MIN_PLAUSIBLE_PRICE_KZT = 40_000     # cheapest real wall split in the data costs ~85,000
OUT_OF_SCOPE_BRANDS = {"Polair"}     # cold-room refrigeration units (found in the EDA)

CAPACITY_RANGE_BTU = (5_000, 40_000)
BTU_PER_M2_RANGE = (150, 700)        # market norm is ~340 BTU/h per m² (12,000 BTU for 35 m²)
COOLING_POWER_TO_CAPACITY = (0.7, 1.3)   # cooling output (W) vs capacity converted to W
HEATING_POWER_TO_CAPACITY = (0.6, 1.8)   # heating output is usually 1.0-1.2x cooling
EER_RANGE = (2.0, 6.0)               # capacity (W) / power consumption (W)
NOISE_RANGE_DB = (15, 70)
MIN_TEMP_RANGE_C = (-40, 10)         # a lower bound of 16 °C means a thermostat setpoint range
MAX_TEMP_RANGE_C = (0, 55)
PIPE_LENGTH_RANGE_M = (1, 100)
OUTDOOR_WEIGHT_RANGE_KG = (10, 100)
LOW_TEMP_THRESHOLD_C = -15           # heats in a Kazakh winter

ENERGY_CLASS_RANK = {"D": 1, "C": 2, "B": 3, "A": 4, "A+": 5, "A++": 6, "A+++": 7}
MIN_BRAND_PRODUCTS = 20              # rarer brands go to "Other"
TARGET_COLUMNS = ["price_kzt", "log_price"]

# Name patterns (checked on rows where the specification is known: ~98 % precision).
INVERTER_IN_NAME = re.compile(r"inverter|инвертор", re.IGNORECASE)
ON_OFF_IN_NAME = re.compile(r"on[/ -]?off", re.IGNORECASE)
INSTALLATION_KIT_IN_NAME = re.compile(r"монтажн|медная инсталляция", re.IGNORECASE)
GIFT_IN_NAME = re.compile(r"\+.*(?:DKT-|DMW-|HVC-|печь|чайник|пылесос|Яндекс)", re.IGNORECASE)

SPEC_PIPE_LENGTH = "Максимальная длина коммуникаций"
SPEC_OUTDOOR_WEIGHT = "Вес внешнего блока"
SPEC_FUNCTION_LISTS = ["Дополнительные режимы", "Другие функции и особенности"]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def log_step(log: list[dict[str, Any]], step: str, column: str, rows: int, action: str) -> None:
    """Append one record to the change log (also used for the JSON report)."""
    log.append({"step": step, "column": column, "rows": int(rows), "action": action})


def outside(series: pd.Series, low: float, high: float) -> pd.Series:
    """True where a value is present and outside ``[low, high]``."""
    return series.notna() & ~series.between(low, high)


def parse_number(text: Any) -> float:
    """First number in a text such as ``"7.5 кг"`` or ``"8,5 кг"``; NaN if none."""
    if not isinstance(text, str):
        return np.nan
    match = re.search(r"-?\d+(?:[.,]\d+)?", text)
    return float(match.group().replace(",", ".")) if match else np.nan


def count_list_items(text: Any) -> int:
    """Number of items in a Kaspi list value such as ``"ночной; авто"`` (0 if empty)."""
    if not isinstance(text, str) or not text.strip():
        return 0
    return len([item for item in re.split(r"[;,]", text) if item.strip()])


def fill_with_group_median(frame: pd.DataFrame, column: str, by: str | list[str]) -> pd.Series:
    """Fill NaN with the median of the row's own group; groups without data use the overall median."""
    group_median = frame.groupby(by, observed=True)[column].transform("median")
    return frame[column].fillna(group_median).fillna(frame[column].median())


def capacity_from_area(frame: pd.DataFrame, btu_per_m2: float | None = None) -> pd.Series:
    """Capacity, or room area x BTU per m² where it is missing, kept inside the plausible range.

    ``btu_per_m2`` defaults to the median of ``frame``; pass a constant to make the result
    independent of the other rows (needed when one new record is prepared on its own).
    """
    if btu_per_m2 is None:
        btu_per_m2 = (frame["cooling_capacity_btu"] / frame["room_area_m2"]).median()
    estimate = (frame["room_area_m2"] * btu_per_m2).round().clip(*CAPACITY_RANGE_BTU)
    return frame["cooling_capacity_btu"].fillna(estimate)


def capacity_band(btu: pd.Series) -> pd.Series:
    """Capacity groups for group-wise imputation (every value falls into one band)."""
    return pd.cut(btu, bins=[0, 8_000, 10_500, 15_000, 21_000, 27_000, np.inf],
                  labels=["<=8k", "9k", "12k", "18k", "24k", ">=28k"])


def iqr_bounds(series: pd.Series, factor: float = 1.5) -> tuple[float, float]:
    """Lower and upper IQR fences ``Q1 - factor*IQR`` and ``Q3 + factor*IQR``."""
    q1, q3 = series.quantile([0.25, 0.75])
    return q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)


def zscore_outliers(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Boolean mask of values with ``|x - mean| / std > threshold``."""
    z = (series - series.mean()) / series.std()
    return (z.abs() > threshold).fillna(False)


# ---------------------------------------------------------------------------
# 1. Rows and columns that are removed
# ---------------------------------------------------------------------------
def drop_rows(frame: pd.DataFrame, log: list) -> pd.DataFrame:
    """Remove rows that are out of scope or unreliable as a whole (lecture: "Drop")."""
    out_of_scope = frame["brand"].isin(OUT_OF_SCOPE_BRANDS)
    log_step(log, "drop rows", "brand", out_of_scope.sum(),
             "cold-room refrigeration units (Polair), not air conditioners")
    implausible_price = frame["price_kzt"] < MIN_PLAUSIBLE_PRICE_KZT
    log_step(log, "drop rows", "price_kzt", implausible_price.sum(),
             f"price below {MIN_PLAUSIBLE_PRICE_KZT:,} KZT and specifications that contradict each other")
    duplicates = frame.duplicated("product_id")
    log_step(log, "drop rows", "product_id", duplicates.sum(), "duplicate product id")
    return frame[~(out_of_scope | implausible_price | duplicates)].reset_index(drop=True)


def drop_columns(frame: pd.DataFrame, log: list) -> pd.DataFrame:
    """Drop empty, constant and helper columns."""
    empty = [c for c in frame.columns if frame[c].isna().all()]
    constant = [c for c in frame.columns if c not in empty and frame[c].nunique(dropna=False) == 1]
    helpers = ["raw_specifications", "scraped_at", "price_thousand_kzt", "brand_top10",
               "rating_given", "btu_class"]
    for column in empty:
        log_step(log, "drop column", column, len(frame), "always empty")
    for column in constant:
        log_step(log, "drop column", column, len(frame), f"constant value {frame[column].iloc[0]!r}")
    return frame.drop(columns=empty + constant + [c for c in helpers if c in frame])


# ---------------------------------------------------------------------------
# 2. Wrong units and impossible values
# ---------------------------------------------------------------------------
def clean_capacity(frame: pd.DataFrame, log: list) -> pd.DataFrame:
    """Repair ``cooling_capacity_btu`` using its relation with room area (always filled)."""
    btu = frame["cooling_capacity_btu"].copy()
    area = frame["room_area_m2"]

    in_thousands = btu < 100                      # "12" instead of 12,000
    btu[in_thousands] *= 1000
    log_step(log, "fix units", "cooling_capacity_btu", in_thousands.sum(), "thousands of BTU -> BTU (x1000)")

    # Capacity written in watts: e.g. 5,280 for an 18,000 BTU unit (5,280 W x 3.412 = 18,016 BTU).
    low, high = BTU_PER_M2_RANGE
    in_watts = (btu / area < low) & (btu * BTU_PER_WATT / area).between(low, high)
    btu[in_watts] *= BTU_PER_WATT
    log_step(log, "fix units", "cooling_capacity_btu", in_watts.sum(), "watts -> BTU (x3.412)")

    implausible = outside(btu, *CAPACITY_RANGE_BTU) | outside(btu / area, low, high)
    btu[implausible] = np.nan
    log_step(log, "invalid -> NaN", "cooling_capacity_btu", implausible.sum(),
             "outside 5,000-40,000 BTU or does not match the room area")
    return frame.assign(cooling_capacity_btu=btu.round())


def clean_power(frame: pd.DataFrame, log: list, btu_per_m2: float | None = None) -> pd.DataFrame:
    """Rescale power columns given in kW and remove values that contradict the capacity."""
    frame = frame.copy()
    # Reference capacity: published value, or the estimate from room area (always filled).
    capacity_w = capacity_from_area(frame, btu_per_m2) * WATTS_PER_BTU
    for column in ["cooling_power_w", "heating_power_w", "cooling_consumption_w", "heating_consumption_w"]:
        in_kw = frame[column] < 20                # "2.65" instead of 2,650 W
        frame.loc[in_kw, column] *= 1000
        log_step(log, "fix units", column, in_kw.sum(), "kW -> W (x1000)")

    checks = {
        "cooling_power_w": (frame["cooling_power_w"] / capacity_w, COOLING_POWER_TO_CAPACITY,
                            "does not match capacity (often the consumption or BTU was entered)"),
        "heating_power_w": (frame["heating_power_w"] / capacity_w, HEATING_POWER_TO_CAPACITY,
                            "does not match capacity"),
        "cooling_consumption_w": (capacity_w / frame["cooling_consumption_w"], EER_RANGE,
                                  "efficiency (capacity / consumption) outside 2-6"),
        "heating_consumption_w": (capacity_w / frame["heating_consumption_w"], EER_RANGE,
                                  "efficiency (capacity / consumption) outside 2-6"),
    }
    for column, (ratio, (low, high), reason) in checks.items():
        implausible = outside(ratio, low, high)
        frame.loc[implausible, column] = np.nan
        log_step(log, "invalid -> NaN", column, implausible.sum(), reason)
    return frame


def clean_noise_and_temperatures(frame: pd.DataFrame, log: list) -> pd.DataFrame:
    """Impossible noise levels and operating temperatures -> NaN."""
    frame = frame.copy()
    noise_bad = outside(frame["noise_level_db"], *NOISE_RANGE_DB)
    frame.loc[noise_bad, "noise_level_db"] = np.nan
    log_step(log, "invalid -> NaN", "noise_level_db", noise_bad.sum(), "outside 15-70 dB")

    # "16-32" is the thermostat setpoint range, not the outdoor operating range: both bounds are wrong.
    setpoint = outside(frame["min_operating_temp_c"], *MIN_TEMP_RANGE_C)
    max_bad = setpoint | outside(frame["max_operating_temp_c"], *MAX_TEMP_RANGE_C)
    frame.loc[setpoint, "min_operating_temp_c"] = np.nan
    frame.loc[max_bad, "max_operating_temp_c"] = np.nan
    log_step(log, "invalid -> NaN", "min_operating_temp_c", setpoint.sum(),
             "lower bound above 10 °C: thermostat setpoint range")
    log_step(log, "invalid -> NaN", "max_operating_temp_c", max_bad.sum(),
             "setpoint range, negative (heating limit only) or above 55 °C")
    return frame


def clean_rating(frame: pd.DataFrame, log: list) -> pd.DataFrame:
    """Kaspi shows rating 0 when nobody rated: a sentinel value, not a real rating."""
    not_rated = frame["rating"] == 0
    log_step(log, "sentinel -> NaN", "rating", not_rated.sum(), "0 means 'not rated'")
    return frame.assign(rating=frame["rating"].mask(not_rated))


def normalize_refrigerant(value: Any) -> str:
    """'R 410A', 'R 410' -> 'R410A'; 'R 32' -> 'R32'; other gases -> 'other'; NaN -> 'unknown'."""
    if not isinstance(value, str):
        return "unknown"
    compact = value.replace(" ", "").upper()
    if compact == "R32":
        return "R32"
    if compact in {"R410", "R410A"}:
        return "R410A"
    return "other"


def normalize_color(value: Any) -> str:
    """Group the 18 published colours into white / black / grey-silver / other."""
    if not isinstance(value, str):
        return "unknown"
    first = value.split(";")[0].strip().lower().replace("‑", "-")
    if first == "белый":
        return "white"
    if first == "черный":
        return "black"
    if first in {"серый", "серебристый", "графит", "темно-серый", "стальной"}:
        return "grey_silver"
    return "other"


def clean_categories(frame: pd.DataFrame, log: list) -> pd.DataFrame:
    """Normalise the spelling of categorical columns (consistency)."""
    frame = frame.copy()
    before = frame["refrigerant"].nunique()
    frame["refrigerant"] = frame["refrigerant"].map(normalize_refrigerant)
    log_step(log, "normalise", "refrigerant", len(frame),
             f"{before} spellings -> {frame['refrigerant'].nunique()} groups (R32, R410A, other, unknown)")
    frame["color_group"] = frame["color"].map(normalize_color)
    log_step(log, "normalise", "color", len(frame), "18 colours -> white, black, grey_silver, other")
    return frame


# ---------------------------------------------------------------------------
# 3. Extra numbers from raw_specifications
# ---------------------------------------------------------------------------
def extract_spec_features(frame: pd.DataFrame, log: list) -> pd.DataFrame:
    """Parse pipe length, outdoor unit weight and the number of listed functions."""
    specs = frame["raw_specifications"].map(json.loads)
    pipe = specs.map(lambda s: parse_number(s.get(SPEC_PIPE_LENGTH)))
    weight = specs.map(lambda s: parse_number(s.get(SPEC_OUTDOOR_WEIGHT)))
    pipe_bad, weight_bad = outside(pipe, *PIPE_LENGTH_RANGE_M), outside(weight, *OUTDOOR_WEIGHT_RANGE_KG)
    log_step(log, "new column", "max_pipe_length_m", pipe.notna().sum(), f"parsed from '{SPEC_PIPE_LENGTH}'")
    log_step(log, "invalid -> NaN", "max_pipe_length_m", pipe_bad.sum(), "outside 1-100 m")
    log_step(log, "new column", "outdoor_unit_weight_kg", weight.notna().sum(),
             f"parsed from '{SPEC_OUTDOOR_WEIGHT}'")
    log_step(log, "invalid -> NaN", "outdoor_unit_weight_kg", weight_bad.sum(), "outside 10-100 kg")
    return frame.assign(
        max_pipe_length_m=pipe.mask(pipe_bad),
        outdoor_unit_weight_kg=weight.mask(weight_bad),
        n_specifications=specs.map(len),
        n_extra_functions=specs.map(lambda s: sum(count_list_items(s.get(k)) for k in SPEC_FUNCTION_LISTS)),
    )


# ---------------------------------------------------------------------------
# 4. Missing values
# ---------------------------------------------------------------------------
def impute(frame: pd.DataFrame, log: list) -> pd.DataFrame:
    """Fill every remaining gap. An ``*_missing`` indicator is added before filling."""
    frame = frame.copy()

    def indicator(column: str, name: str | None = None) -> pd.Series:
        mask = frame[column].isna()
        frame[name or f"{column}_missing"] = mask.astype(int)
        return mask

    # --- Default from another column: inverter written in the product name.
    missing = indicator("inverter")
    from_name = pd.Series(pd.NA, index=frame.index, dtype="boolean")
    from_name[frame["name"].str.contains(ON_OFF_IN_NAME)] = False
    from_name[frame["name"].str.contains(INVERTER_IN_NAME)] = True
    filled = missing & from_name.notna()
    frame["inverter"] = frame["inverter"].fillna(from_name)
    log_step(log, "default from name", "inverter", filled.sum(), "'inverter' / 'on-off' in the product name")

    # --- Zero fill. Yes/no features that the seller did not publish -> 0 ("not advertised").
    for column in ["inverter", "wifi", "dehumidification"]:
        if f"{column}_missing" not in frame:
            indicator(column)
        missing = frame[column].isna()
        frame[column] = frame[column].fillna(False).astype(int)
        log_step(log, "fill 0", column, missing.sum(), "not published -> 0, indicator column kept")
    for column in ["heating_supported", "installation_kit"]:
        frame[column] = frame[column].fillna(False).astype(int)

    # --- Domain default: capacity from room area (median BTU per m²), then cooling power from capacity.
    missing = indicator("cooling_capacity_btu", "capacity_imputed")
    btu_per_m2 = (frame["cooling_capacity_btu"] / frame["room_area_m2"]).median()
    frame["cooling_capacity_btu"] = capacity_from_area(frame)
    log_step(log, "fill from relation", "cooling_capacity_btu", missing.sum(),
             f"room area x median {btu_per_m2:.0f} BTU per m²")
    frame["btu_class"] = frame["cooling_capacity_btu"].map(eda.btu_class)
    frame["capacity_band"] = capacity_band(frame["cooling_capacity_btu"])

    missing = frame["cooling_power_w"].isna()
    frame["cooling_power_w"] = frame["cooling_power_w"].fillna(
        (frame["cooling_capacity_btu"] * WATTS_PER_BTU).round())
    log_step(log, "fill from relation", "cooling_power_w", missing.sum(), "capacity x 0.293 W per BTU")

    # --- Zero fill with meaning: a unit without heating mode has 0 W heating power and consumption.
    no_heating = frame["heating_supported"].eq(0)
    for column in ["heating_power_w", "heating_consumption_w"]:
        missing = indicator(column)
        zero = missing & no_heating
        frame.loc[zero, column] = 0.0
        log_step(log, "fill 0", column, zero.sum(), "no heating mode -> 0 W")

    # --- Group-wise median (lecture: numeric column that depends on a group).
    group_fills = {
        "heating_power_w": "capacity_band",
        "cooling_consumption_w": ["capacity_band", "inverter"],
        "heating_consumption_w": ["capacity_band", "inverter"],
        "min_operating_temp_c": "inverter",
        "max_operating_temp_c": "inverter",
        "max_pipe_length_m": "capacity_band",
        "outdoor_unit_weight_kg": "capacity_band",
    }
    for column, by in group_fills.items():
        if f"{column}_missing" not in frame:
            indicator(column)
        missing = frame[column].isna()
        frame[column] = fill_with_group_median(frame, column, by)
        log_step(log, "fill group median", column, missing.sum(), f"median by {by}")

    # --- Mean: noise is nearly symmetric (mean 39.1 dB, median 40 dB).
    missing = indicator("noise_level_db")
    frame["noise_level_db"] = frame["noise_level_db"].fillna(round(frame["noise_level_db"].mean(), 1))
    log_step(log, "fill mean", "noise_level_db", missing.sum(), "overall mean")

    # --- Median for a skewed numeric column with an informative gap.
    missing = frame["rating"].isna()
    frame["has_rating"] = (~missing).astype(int)
    frame["rating"] = frame["rating"].fillna(frame["rating"].median())
    log_step(log, "fill median", "rating", missing.sum(), "median of rated products, has_rating flag")

    # --- Categorical defaults: the mode, or an explicit "unknown" category.
    missing = frame["energy_efficiency_class"].isna()
    mode = frame["energy_efficiency_class"].mode().iloc[0]
    frame["energy_efficiency_class"] = frame["energy_efficiency_class"].fillna(mode)
    log_step(log, "fill mode", "energy_efficiency_class", missing.sum(), f"mode {mode!r}")

    missing = frame["country_of_origin"].isna()
    frame["country_of_origin"] = frame["country_of_origin"].fillna("unknown")
    log_step(log, "fill default", "country_of_origin", missing.sum(), "'unknown' category")
    return frame


# ---------------------------------------------------------------------------
# 5. New features
# ---------------------------------------------------------------------------
def add_features(frame: pd.DataFrame, log: list) -> pd.DataFrame:
    """Derive new columns from existing ones (no column uses the price except the target)."""
    capacity_w = frame["cooling_capacity_btu"] * WATTS_PER_BTU
    eer = capacity_w / frame["cooling_consumption_w"]
    country = frame["country_of_origin"]
    brand_counts = frame["brand"].map(frame["brand"].value_counts())
    new = {
        "log_price": np.log(frame["price_kzt"]),
        "capacity_kw": (capacity_w / 1000).round(2),
        "btu_per_m2": (frame["cooling_capacity_btu"] / frame["room_area_m2"]).round(1),
        "eer": eer.round(2),
        "energy_class_rank": frame["energy_efficiency_class"].astype(str).map(ENERGY_CLASS_RANK),
        "operating_temp_range_c": frame["max_operating_temp_c"] - frame["min_operating_temp_c"],
        "low_temp_heating": (frame["heating_supported"].eq(1)
                             & frame["min_operating_temp_c"].le(LOW_TEMP_THRESHOLD_C)).astype(int),
        "kit_in_name": frame["name"].str.contains(INSTALLATION_KIT_IN_NAME).astype(int),
        "gift_in_name": frame["name"].str.contains(GIFT_IN_NAME).astype(int),
        "log_reviews": np.log1p(frame["reviews_count"]).round(3),
        "multi_seller": frame["sellers_count"].gt(1).astype(int),
        "brand_product_count": brand_counts,
        "brand_group": frame["brand"].where(brand_counts >= MIN_BRAND_PRODUCTS, "Other"),
        "country_group": np.select([country.eq("Китай"), country.eq("unknown")], ["china", "unknown"], "other"),
        "second_collection_day": frame["scraped_date"].astype(str).ne("2026-11-30").astype(int),
    }
    for column in new:
        log_step(log, "new feature", column, len(frame), "derived")
    return frame.assign(**new)


# ---------------------------------------------------------------------------
# 6. Outliers
# ---------------------------------------------------------------------------
def flag_price_outliers(frame: pd.DataFrame, log: list) -> pd.DataFrame:
    """IQR rule on log(price). Rows stay; a flag column lets the model stage decide."""
    low, high = iqr_bounds(frame["log_price"])
    flag = ~frame["log_price"].between(low, high)
    log_step(log, "flag outliers", "price_kzt", flag.sum(),
             f"log price outside IQR fences ({np.exp(low):,.0f}-{np.exp(high):,.0f} KZT)")
    return frame.assign(price_outlier=flag.astype(int))


# ---------------------------------------------------------------------------
# 7. Encoding to a numeric model table
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "cooling_capacity_btu", "room_area_m2", "heating_power_w", "cooling_consumption_w",
    "heating_consumption_w", "noise_level_db", "min_operating_temp_c", "max_operating_temp_c",
    "max_pipe_length_m", "outdoor_unit_weight_kg", "n_specifications", "n_extra_functions",
    "rating", "reviews_count", "log_reviews", "sellers_count", "brand_product_count",
    "btu_per_m2", "eer", "energy_class_rank", "operating_temp_range_c",
]
BINARY_FEATURES = [
    "inverter", "wifi", "heating_supported", "dehumidification", "installation_kit",
    "has_rating", "low_temp_heating", "kit_in_name", "gift_in_name", "multi_seller",
    "second_collection_day",
]
ONE_HOT_FEATURES = ["brand_group", "refrigerant", "country_group", "color_group", "capacity_band"]
# Kept next to the target but NOT a feature: it is computed from the price (leakage).
META_COLUMNS = ["product_id", "price_outlier"]


def encode(clean: pd.DataFrame) -> pd.DataFrame:
    """Numeric table for modelling: id, target, numeric and binary features, one-hot categories.

    Column order: ``META_COLUMNS``, ``TARGET_COLUMNS``, then the features.

    Energy class is ordinal and enters as ``energy_class_rank``. Nominal categories are
    one-hot encoded with ``pd.get_dummies``. Nothing is scaled here: scalers are fitted on
    the training split in Week 14.
    """
    indicators = [c for c in clean.columns if c.endswith("_missing") or c == "capacity_imputed"]
    dummies = pd.get_dummies(clean[ONE_HOT_FEATURES], prefix=ONE_HOT_FEATURES, dtype=int)
    return pd.concat(
        [clean[META_COLUMNS + TARGET_COLUMNS + NUMERIC_FEATURES + BINARY_FEATURES + indicators], dummies],
        axis=1,
    )


# ---------------------------------------------------------------------------
# Data contract (lecture: validate before loading)
# ---------------------------------------------------------------------------
CONTRACT: dict[str, dict[str, Any]] = {
    "product_id": {"unique": True, "not_null": True},
    "price_kzt": {"min": MIN_PLAUSIBLE_PRICE_KZT, "max": 5_000_000, "not_null": True},
    "cooling_capacity_btu": {"min": CAPACITY_RANGE_BTU[0], "max": CAPACITY_RANGE_BTU[1], "not_null": True},
    "room_area_m2": {"min": 5, "max": 200, "not_null": True},
    "noise_level_db": {"min": NOISE_RANGE_DB[0], "max": NOISE_RANGE_DB[1], "not_null": True},
    "eer": {"min": 1.0, "max": 8.0, "not_null": True},
    "rating": {"min": 1, "max": 5, "not_null": True},
    "refrigerant": {"allowed": {"R32", "R410A", "other", "unknown"}},
    "energy_efficiency_class": {"allowed": set(ENERGY_CLASS_RANK)},
    "brand": {"not_null": True},
}


def validate(frame: pd.DataFrame, contract: dict[str, dict[str, Any]] = CONTRACT) -> list[str]:
    """Return every contract violation at once (empty list = the table may be saved)."""
    errors = []
    for column, rules in contract.items():
        if column not in frame:
            errors.append(f"{column}: column is missing")
            continue
        values = frame[column]
        if rules.get("not_null") and values.isna().any():
            errors.append(f"{column}: {int(values.isna().sum())} missing values")
        if rules.get("unique") and values.duplicated().any():
            errors.append(f"{column}: {int(values.duplicated().sum())} duplicates")
        if "min" in rules and (values < rules["min"]).any():
            errors.append(f"{column}: {int((values < rules['min']).sum())} values below {rules['min']}")
        if "max" in rules and (values > rules["max"]).any():
            errors.append(f"{column}: {int((values > rules['max']).sum())} values above {rules['max']}")
        if "allowed" in rules:
            bad = ~values.astype(str).isin(rules["allowed"])
            if bad.any():
                errors.append(f"{column}: {int(bad.sum())} values not in {sorted(rules['allowed'])}")
    return errors


# ---------------------------------------------------------------------------
# Whole pipeline
# ---------------------------------------------------------------------------
def preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run every step on the typed analysis view and return ``(clean table, change log)``."""
    log: list[dict[str, Any]] = []
    frame = drop_rows(raw, log)
    frame = clean_capacity(frame, log)
    frame = clean_power(frame, log)
    frame = clean_noise_and_temperatures(frame, log)
    frame = clean_rating(frame, log)
    frame = clean_categories(frame, log)
    frame = extract_spec_features(frame, log)
    frame = drop_columns(frame, log)
    frame = impute(frame, log)
    frame = add_features(frame, log)
    frame = flag_price_outliers(frame, log)
    return frame, log
