"""Tests for the final project: prepare(), the model pipeline, predictions and the CLI."""

import numpy as np
import pandas as pd
import pytest

import pipeline
from src import config, model, predict, prepare


@pytest.fixture(scope="module")
def raw_sample():
    raw = pd.read_csv(config.RAW_CSV_PATH, dtype={"product_id": "string"})
    clean, _ = prepare.clean_rows(raw)
    return clean.sample(300, random_state=0).reset_index(drop=True)


def test_clean_rows_removes_out_of_scope_and_duplicates():
    raw = pd.DataFrame({
        "product_id": ["1", "1", "2", "3", "4"],
        "brand": ["A", "A", "Polair", "B", "C"],
        "price_kzt": [200_000, 200_000, 500_000, 14_999, None],
    })
    clean, removed = prepare.clean_rows(raw)
    assert clean["product_id"].tolist() == ["1"]
    assert removed["exact duplicates"] == 1 and removed["no price"] == 1


def test_to_yes_no():
    result = prepare.to_yes_no(pd.Series([True, "False", "yes", "1", "maybe", None]))
    assert result.tolist()[:4] == ["yes", "no", "yes", "yes"]
    assert result.iloc[4:].isna().all()


def test_prepare_is_row_wise(raw_sample):
    """A row prepared alone gives the same features as inside the whole table."""
    table = prepare.prepare(raw_sample)[config.FEATURES]
    alone = pd.concat([prepare.prepare(raw_sample.iloc[[i]])[config.FEATURES] for i in range(20)],
                      ignore_index=True)
    pd.testing.assert_frame_equal(alone, table.head(20), check_dtype=False)


def test_prepare_minimal_record_and_text_numbers():
    data = prepare.prepare(pd.DataFrame([{"brand": "Midea", "room_area_m2": "35",
                                          "cooling_capacity_btu": "12", "inverter": "True"}]))
    row = data.iloc[0]
    assert row["cooling_capacity_btu"] == 12000          # thousands repaired
    assert row["inverter"] == "yes"
    assert set(config.FEATURES) <= set(data.columns)


@pytest.mark.parametrize("record, message", [
    ({"room_area_m2": 35}, "missing required column(s): brand"),
    ({"brand": "LG"}, "room_area_m2"),
    ({"brand": "LG", "room_area_m2": "abc"}, "positive number"),
    ({"brand": "", "room_area_m2": 30}, "'brand' is empty"),
])
def test_check_columns_gives_clear_errors(record, message):
    with pytest.raises(prepare.MissingColumnsError, match=message.replace("(", r"\(").replace(")", r"\)")):
        prepare.prepare(pd.DataFrame([record]))


def test_capper_learns_limits_on_fit_only():
    capper = model.IQRCapper(factor=1.5).fit(pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]}))
    # Q1 = 1.75, Q3 = 3.25, IQR = 1.5 -> limits -0.5 and 5.5
    assert capper.transform(pd.DataFrame({"x": [100.0, -100.0, np.nan]})).ravel()[:2].tolist() == [5.5, -0.5]
    assert np.isnan(capper.transform(pd.DataFrame({"x": [np.nan]}))[0, 0])


def test_pipeline_fits_and_handles_unseen_brand(raw_sample):
    data = prepare.prepare(raw_sample)
    fitted = model.candidate_models()["ridge_log_all_brands"].fit(data[config.FEATURES], data[config.TARGET])
    new = prepare.prepare(pd.DataFrame([{"brand": "NeverSeenBrand", "room_area_m2": 30}]))
    prediction = fitted.predict(new[config.FEATURES])[0]
    assert 30_000 < prediction < 3_000_000
    coefs = model.coefficients(fitted)
    assert {"feature", "coef", "effect_pct"} <= set(coefs.columns)


def test_parse_record():
    frame = predict.parse_record(["brand=Midea", "room_area_m2=35"])
    assert frame.iloc[0].to_dict() == {"brand": "Midea", "room_area_m2": "35"}
    with pytest.raises(ValueError, match="unknown column 'area'"):
        predict.parse_record(["area=35"])
    with pytest.raises(ValueError, match="column=value"):
        predict.parse_record(["brand"])


def test_cli_prints_error_instead_of_traceback(capsys):
    assert pipeline.main(["predict", "--record", "cooling_capacity_btu=12000"]) == 1
    assert "missing required column(s)" in capsys.readouterr().err


def test_run_all_calls_scraper_then_training(monkeypatch):
    """No network: the scraper and the training are replaced by stubs that record their calls."""
    calls = []
    monkeypatch.setattr(pipeline.scraper, "run", lambda **kwargs: calls.append(("scrape", kwargs)))
    monkeypatch.setattr(pipeline, "train_and_report", lambda: calls.append(("train", None)))
    assert pipeline.main(["run-all", "--ignore-visit-time", "--max-products", "50"]) == 0
    assert [name for name, _ in calls] == ["scrape", "train"]
    kwargs = calls[0][1]
    assert kwargs["max_products"] == 50 and kwargs["respect_visit_time"] is False
    assert kwargs["delay_seconds"] >= config.CRAWL_DELAY_SECONDS
    calls.clear()
    assert pipeline.main(["run-all", "--skip-scrape"]) == 0
    assert [name for name, _ in calls] == ["train"]
