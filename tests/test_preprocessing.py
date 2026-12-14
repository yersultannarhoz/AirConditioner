"""Unit tests for the Week 13 preprocessing rules (small hand-made frames, no files)."""

import json

import numpy as np
import pandas as pd
import pytest

from src import preprocessing as pp


def test_parse_number_and_list_items():
    assert pp.parse_number("7.5 кг") == 7.5
    assert pp.parse_number("8,5 кг") == 8.5
    assert np.isnan(pp.parse_number(None))
    assert pp.count_list_items("ночной; автоматический режим") == 2
    assert pp.count_list_items(np.nan) == 0


@pytest.mark.parametrize("value, expected", [
    ("R 32", "R32"), ("R 410A", "R410A"), ("R 410", "R410A"),
    ("R136a", "other"), (None, "unknown"), (np.nan, "unknown"),
])
def test_normalize_refrigerant(value, expected):
    assert pp.normalize_refrigerant(value) == expected


@pytest.mark.parametrize("value, expected", [
    ("белый", "white"), ("белый; серый", "white"), ("темно‑серый", "grey_silver"),
    ("золотистый", "other"), (None, "unknown"),
])
def test_normalize_color(value, expected):
    assert pp.normalize_color(value) == expected


def test_clean_capacity_fixes_thousands_and_watts():
    frame = pd.DataFrame({
        "cooling_capacity_btu": [12.0, 5280.0, 77000.0, 9000.0, np.nan],
        "room_area_m2": [36.0, 50.0, 20.0, 26.0, 30.0],
    })
    log = []
    result = pp.clean_capacity(frame, log)["cooling_capacity_btu"]
    assert result[0] == 12000                       # thousands -> x1000
    assert result[1] == round(5280 * pp.BTU_PER_WATT)  # watts -> BTU
    assert np.isnan(result[2])                      # impossible -> NaN
    assert result[3] == 9000                        # untouched
    assert np.isnan(result[4])                      # missing stays missing
    assert [entry["rows"] for entry in log] == [1, 1, 1]


def test_clean_noise_and_temperatures():
    frame = pd.DataFrame({
        "noise_level_db": [5.0, 40.0],
        "min_operating_temp_c": [16.0, -15.0],
        "max_operating_temp_c": [32.0, -20.0],
    })
    result = pp.clean_noise_and_temperatures(frame, [])
    assert result["noise_level_db"].isna().tolist() == [True, False]
    assert result["min_operating_temp_c"].isna().tolist() == [True, False]   # setpoint range
    assert result["max_operating_temp_c"].isna().tolist() == [True, True]    # setpoint / negative


def test_fill_with_group_median_falls_back_to_overall():
    frame = pd.DataFrame({"group": ["a", "a", "a", "b"], "x": [1.0, 3.0, np.nan, np.nan]})
    assert pp.fill_with_group_median(frame, "x", "group").tolist() == [1.0, 3.0, 2.0, 2.0]


def test_zscore_misses_outlier_in_small_sample_but_iqr_finds_it():
    # Lecture slide 17: with n=10 the largest possible |z| is 2.85.
    values = pd.Series([12_000] * 9 + [950_000], dtype=float)
    assert not pp.zscore_outliers(values).any()
    low, high = pp.iqr_bounds(values)
    assert (values > high).sum() == 1


def test_validate_reports_every_problem():
    frame = pd.DataFrame({"id": [1, 1], "price": [-5, 10], "city": ["Almaty", "Paris"]})
    contract = {
        "id": {"unique": True},
        "price": {"min": 0},
        "city": {"allowed": {"Almaty"}},
        "missing_col": {"not_null": True},
    }
    errors = pp.validate(frame, contract)
    assert len(errors) == 4


def _raw_frame():
    """Three tiny products shaped like the EDA analysis view."""
    specs = json.dumps({"Максимальная длина коммуникаций": "15 м", "Вес внешнего блока": "25 кг",
                        "Дополнительные режимы": "ночной; авто"}, ensure_ascii=False)
    return pd.DataFrame({
        "product_id": ["1", "2", "3", "4"],
        "name": ["A Inverter белый", "B on/off белый + монтажный комплект", "Polair X", "C 12"],
        "brand": ["A", "B", "Polair", "C"],
        "model": ["x", "y", "z", "w"],
        "price_kzt": [200_000, 120_000, 500_000, 150_000],
        "rating": [5.0, 0.0, 4.0, 4.5],
        "reviews_count": [10, 0, 1, 3],
        "sellers_count": [3, 1, 1, 2],
        "product_url": ["u"] * 4,
        "conditioner_type": ["сплит-система"] * 4,
        "installation_type": ["настенный"] * 4,
        "inverter": pd.array([pd.NA, pd.NA, False, True], dtype="boolean"),
        "cooling_capacity_btu": [12000.0, 9.0, 5000.0, np.nan],
        "room_area_m2": [35.0, 26.0, 9.0, 36.0],
        "cooling_power_w": [3500.0, 2.6, np.nan, 1000.0],
        "heating_power_w": [3700.0, np.nan, np.nan, np.nan],
        "cooling_consumption_w": [1100.0, 0.8, np.nan, np.nan],
        "heating_consumption_w": [1050.0, np.nan, np.nan, np.nan],
        "energy_efficiency_class": pd.Categorical(["A++", np.nan, "A", "A"],
                                                  categories=["A+++", "A++", "A+", "A", "B", "C", "D"]),
        "noise_level_db": [38.0, 5.0, 40.0, np.nan],
        "refrigerant": ["R 32", "R 410", None, "R 410A"],
        "wifi": pd.array([True, pd.NA, False, False], dtype="boolean"),
        "heating_supported": pd.array([True, False, True, True], dtype="boolean"),
        "dehumidification": pd.array([True, pd.NA, False, True], dtype="boolean"),
        "installation_kit": pd.array([False, True, False, False], dtype="boolean"),
        "min_operating_temp_c": [-15.0, 16.0, -25.0, np.nan],
        "max_operating_temp_c": [43.0, 32.0, -15.0, np.nan],
        "warranty_months": [np.nan] * 4,
        "country_of_origin": ["Китай", None, "Россия", "Китай"],
        "color": ["белый", "белый", "белый", "черный"],
        "city": ["Almaty"] * 4,
        "scraped_at": ["2026-11-30T10:00:00+00:00"] * 4,
        "raw_specifications": [specs, "{}", "{}", "{}"],
        "scraped_date": pd.to_datetime(["2026-11-30", "2026-11-30", "2026-11-30", "2026-12-03"]).date,
    })


def test_preprocess_end_to_end_on_tiny_frame():
    clean, log = pp.preprocess(_raw_frame())
    assert clean["product_id"].tolist() == ["1", "2", "4"]          # Polair removed
    assert not clean[pp.NUMERIC_FEATURES + pp.BINARY_FEATURES].isna().any().any()
    assert "warranty_months" not in clean and "city" not in clean   # empty / constant dropped
    row_b = clean.set_index("product_id").loc["2"]
    assert row_b["cooling_capacity_btu"] == 9000                    # thousands fixed
    assert row_b["inverter"] == 0 and row_b["inverter_missing"] == 1  # "on/off" in name
    assert row_b["heating_power_w"] == 0                            # no heating mode -> 0 W
    assert row_b["has_rating"] == 0 and row_b["refrigerant"] == "R410A"
    assert row_b["kit_in_name"] == 1
    assert clean.set_index("product_id").loc["1", "inverter"] == 1  # "Inverter" in name
    assert clean.set_index("product_id").loc["4", "capacity_imputed"] == 1
    assert any(entry["step"] == "flag outliers" for entry in log)


def test_encode_is_numeric_and_excludes_leaky_columns():
    clean, _ = pp.preprocess(_raw_frame())
    model = pp.encode(clean)
    features = model.drop(columns=pp.META_COLUMNS + pp.TARGET_COLUMNS)
    assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes)
    assert "price_outlier" not in features
    assert any(column.startswith("refrigerant_") for column in features)
