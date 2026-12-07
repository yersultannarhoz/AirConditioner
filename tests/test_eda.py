"""Unit tests for the EDA helpers (no network, no plotting)."""

import pandas as pd
import pytest

from src import config, eda


def test_to_boolean_handles_bool_text_and_missing():
    series = pd.Series([True, "False", "true", None, float("nan")])
    result = eda.to_boolean(series)
    assert str(result.dtype) == "boolean"
    assert result.tolist()[:3] == [True, False, True]
    assert result.isna().tolist() == [False, False, False, True, True]


@pytest.mark.parametrize("btu, expected", [
    (12000, "12000"), (11500, "12000"), (9500, "9000"), (7000, "7000"),
    (15000, "other"), (None, "unknown"), (float("nan"), "unknown"),
])
def test_btu_class(btu, expected):
    assert eda.btu_class(btu) == expected


def test_top_n_with_other_keeps_missing():
    series = pd.Series(["a", "a", "a", "b", "b", "c", None])
    result = eda.top_n_with_other(series, 2)
    assert result.tolist()[:6] == ["a", "a", "a", "b", "b", "Other"]
    assert pd.isna(result.iloc[6])


def test_missing_summary_sorted_by_share():
    frame = pd.DataFrame({"x": [1, None, None], "y": [1, 2, None], "z": [1, 2, 3]})
    summary = eda.missing_summary(frame)
    assert summary.index.tolist() == ["x", "y", "z"]
    assert summary.loc["x", "missing"] == 2
    assert summary.loc["x", "missing_pct"] == pytest.approx(66.7)


def test_iqr_outliers():
    series = pd.Series([10, 11, 12, 13, 14, 100, None])
    assert eda.iqr_outliers(series).tolist() == [False, False, False, False, False, True, False]


def test_load_eda_dataset_types(tmp_path):
    rows = [
        {column: None for column in config.ALL_COLUMNS} | {
            "product_id": "1", "brand": "Midea", "price_kzt": 200000, "rating": 0,
            "inverter": "True", "wifi": None, "heating_supported": True,
            "dehumidification": False, "installation_kit": "False",
            "energy_efficiency_class": "A++", "cooling_capacity_btu": 12000,
            "scraped_at": "2026-11-30T20:00:00+00:00",
        },
    ]
    path = tmp_path / "data.csv"
    pd.DataFrame(rows, columns=config.ALL_COLUMNS).to_csv(path, index=False)
    frame = eda.load_eda_dataset(path)
    row = frame.iloc[0]
    assert frame["product_id"].dtype == "string"
    assert bool(row["inverter"]) is True and pd.isna(row["wifi"])
    assert frame["energy_efficiency_class"].cat.ordered
    assert row["price_thousand_kzt"] == 200
    assert pd.isna(row["rating_given"])
    assert row["btu_class"] == "12000"
    assert str(row["scraped_date"]) == "2026-12-01"  # 20:00 UTC is 01:00 next day in Almaty
