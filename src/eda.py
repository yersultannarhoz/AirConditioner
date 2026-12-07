"""Helpers for the Week 12 exploratory data analysis.

The raw CSV stays unchanged. These functions only build an *analysis view*:
they give columns the right dtypes and add a few grouping columns for plots.
Cleaning and imputation belong to Week 13.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config

BOOLEAN_COLUMNS = ["inverter", "wifi", "heating_supported", "dehumidification", "installation_kit"]

# Kaspi's energy classes from best to worst.
ENERGY_CLASS_ORDER = ["A+++", "A++", "A+", "A", "B", "C", "D"]

# Nominal capacities sold on the market (BTU/h). Kaspi values are grouped to the
# nearest of these when they are within the tolerance, otherwise "other".
NOMINAL_BTU_CLASSES = [7000, 9000, 12000, 18000, 24000]
BTU_TOLERANCE = 0.1

# Plot colours: categorical slots 1-3 of the validated reference palette (blue,
# orange, aqua), a neutral for "unknown", and the blue ramp for magnitude.
PALETTE = {
    "blue": "#257de0",
    "orange": "#f47230",
    "aqua": "#00b894",
    "unknown": "#b3b3b3",
    "text": "#191919",
    "text_secondary": "#666666",
    "grid": "#e6e6e6",
    "blue_ramp": ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
    "diverging": ["#1757ac", "#84b9f3", "#efefef", "#f5a3a3", "#c62a2b"],
}


def to_boolean(series: pd.Series) -> pd.Series:
    """Convert True/False values (bool or text) to pandas' nullable boolean dtype."""
    mapping = {True: True, False: False, "True": True, "False": False,
               "true": True, "false": False}
    return series.map(lambda value: mapping.get(value, pd.NA)).astype("boolean")


def btu_class(btu: float | None) -> str:
    """Group a cooling capacity into its nominal class, e.g. 11 900 -> "12000"."""
    if btu is None or pd.isna(btu):
        return "unknown"
    for nominal in NOMINAL_BTU_CLASSES:
        if abs(btu - nominal) <= nominal * BTU_TOLERANCE:
            return str(nominal)
    return "other"


def top_n_with_other(series: pd.Series, n: int, other_label: str = "Other") -> pd.Series:
    """Keep the ``n`` most frequent values and replace the rest with ``other_label``."""
    top = series.value_counts().nlargest(n).index
    return series.where(series.isin(top) | series.isna(), other_label)


def load_eda_dataset(path: Path = config.RAW_CSV_PATH) -> pd.DataFrame:
    """Read the raw CSV and return a typed analysis view.

    Added columns:
    * ``price_thousand_kzt``: price in thousands of KZT, for readable axes;
    * ``rating_given``: rating with 0 replaced by NA (Kaspi shows 0 when nobody rated);
    * ``btu_class``: nominal capacity class (see :func:`btu_class`);
    * ``brand_top10``: brand, with brands outside the 10 largest as "Other";
    * ``scraped_date``: collection date in Almaty time.
    """
    frame = pd.read_csv(path, dtype={"product_id": "string"})
    for column in BOOLEAN_COLUMNS:
        frame[column] = to_boolean(frame[column])
    frame["energy_efficiency_class"] = pd.Categorical(
        frame["energy_efficiency_class"], categories=ENERGY_CLASS_ORDER, ordered=True
    )
    frame["price_thousand_kzt"] = frame["price_kzt"] / 1000
    frame["rating_given"] = frame["rating"].where(frame["rating"] > 0)
    frame["btu_class"] = frame["cooling_capacity_btu"].map(btu_class)
    frame["brand_top10"] = top_n_with_other(frame["brand"], 10)
    scraped = pd.to_datetime(frame["scraped_at"], utc=True)
    frame["scraped_date"] = scraped.dt.tz_convert(f"Etc/GMT-{config.ALMATY_UTC_OFFSET_HOURS}").dt.date
    return frame


def missing_summary(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Return missing count and percentage per column, largest first."""
    subset = frame[columns] if columns else frame
    summary = pd.DataFrame({
        "missing": subset.isna().sum(),
        "missing_pct": (subset.isna().mean() * 100).round(1),
    })
    return summary.sort_values("missing_pct", ascending=False)


def iqr_outliers(series: pd.Series, factor: float = 1.5) -> pd.Series:
    """Boolean mask of values outside ``[Q1 - factor*IQR, Q3 + factor*IQR]`` (NA -> False)."""
    q1, q3 = series.quantile([0.25, 0.75])
    spread = q3 - q1
    mask = (series < q1 - factor * spread) | (series > q3 + factor * spread)
    return mask.fillna(False)
