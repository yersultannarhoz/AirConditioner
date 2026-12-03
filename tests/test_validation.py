"""Unit tests for src/validation.py and the CSV/checkpoint helpers."""

import json

import numpy as np
import pandas as pd

from src import config, scraper, validation


def make_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=config.ALL_COLUMNS)


def valid_row(product_id: str, price: float | None = 150000) -> dict:
    return {
        "product_id": product_id, "name": f"Brand M-{product_id}", "brand": "Brand",
        "price_kzt": price, "product_url": f"https://kaspi.kz/shop/p/x-{product_id}/?c=750000000",
        "conditioner_type": "сплит-система", "installation_type": "настенный",
        "city": "Almaty", "scraped_at": "2026-11-30T10:00:00+00:00",
    }


def test_basic_validation_counts():
    frame = make_frame([valid_row("1"), valid_row("2", None), valid_row("2")])
    summary = validation.basic_validation(frame)
    assert summary["total_products"] == 3
    assert summary["unique_products"] == 2
    assert summary["duplicate_products"] == 1
    assert summary["number_of_columns"] == len(config.ALL_COLUMNS)
    assert summary["prices_collected"] == 2
    assert summary["missing_values_by_column"]["price_kzt"] == 1
    assert summary["missing_values_by_column"]["rating"] == 3
    assert summary["collection_started_utc"].startswith("2026-11-30T10:00")


def test_pilot_checks_pass_on_valid_data():
    checks = validation.pilot_checks(make_frame([valid_row("1"), valid_row("2")]))
    assert all(checks.values()), checks


def test_pilot_checks_detect_problems():
    bad = valid_row("1")
    bad.update({"price_kzt": -5, "name": "", "installation_type": "кассетный", "color": "None"})
    checks = validation.pilot_checks(make_frame([bad, valid_row("1")]))
    assert not checks["product_ids_unique"]
    assert not checks["prices_positive_when_present"]
    assert not checks["names_present"]
    assert not checks["all_wall_mounted"]
    assert not checks["no_placeholder_strings_for_missing"]


def test_pilot_checks_detect_wrong_url():
    row = valid_row("1")
    row["product_url"] = "https://kaspi.kz/shop/p/x-999/"
    assert not validation.pilot_checks(make_frame([row]))["urls_contain_product_id"]


def test_checkpoint_roundtrip_and_sellers_merge(tmp_path):
    checkpoint = tmp_path / "checkpoint.jsonl"
    sellers = tmp_path / "sellers.jsonl"
    record_in = {column: None for column in config.ALL_COLUMNS} | valid_row("1")
    record_out = {column: None for column in config.ALL_COLUMNS} | valid_row("2")
    scraper.append_checkpoint(checkpoint, record_in, None, detail_ok=True)
    scraper.append_checkpoint(checkpoint, record_out, "conditioner_type is 'моноблок'", detail_ok=True)
    sellers.write_text(json.dumps({"product_id": "1", "sellers_count": 4}) + "\n", encoding="utf-8")

    frame, stats = scraper.checkpoint_to_dataframe(checkpoint, sellers)
    assert list(frame["product_id"]) == ["1"]
    assert frame.loc[0, "sellers_count"] == 4
    assert stats["processed_products"] == 2
    assert stats["excluded_products"] == 1
    assert stats["exclusion_reasons"] == {"conditioner_type is 'моноблок'": 1}


def test_csv_export_keeps_nulls_empty_and_utf8(tmp_path):
    frame = make_frame([valid_row("1", np.nan)])
    path = tmp_path / "out.csv"
    scraper.export_csv(frame, path)
    reloaded = pd.read_csv(path, encoding="utf-8", dtype={"product_id": str})
    assert reloaded.loc[0, "installation_type"] == "настенный"
    assert pd.isna(reloaded.loc[0, "price_kzt"])
    assert list(reloaded.columns) == config.ALL_COLUMNS


def test_seconds_until_visit_window():
    from datetime import datetime, timezone
    inside = datetime(2026, 11, 30, 5, 0, tzinfo=timezone.utc)
    before = datetime(2026, 11, 30, 3, 0, tzinfo=timezone.utc)
    after = datetime(2026, 11, 30, 9, 0, tzinfo=timezone.utc)
    assert scraper.seconds_until_visit_window(inside) == 0
    assert scraper.seconds_until_visit_window(before) == 3600
    assert scraper.seconds_until_visit_window(after) == 19 * 3600


def test_sleep_until_rechecks_wall_clock(monkeypatch):
    """After a (simulated) system sleep the wait ends without sleeping the rest."""
    from datetime import datetime, timedelta, timezone
    start = datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc)
    clock = {"now": start}
    sleeps = []

    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock["now"]

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock["now"] += timedelta(hours=2)  # the computer slept for 2 hours

    monkeypatch.setattr(scraper, "datetime", FakeDatetime)
    monkeypatch.setattr(scraper.time, "sleep", fake_sleep)
    scraper.sleep_until(start + timedelta(hours=1))
    assert sleeps == [60.0]
