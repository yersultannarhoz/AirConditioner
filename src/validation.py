"""Basic data quality checks for the collected dataset (no preprocessing)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src import config

KNOWN_LIMITATIONS = [
    "Data reflect a single snapshot of the Almaty catalog at collection time; "
    "prices and seller counts change daily.",
    "price_kzt is the lowest current offer shown in the catalog for Almaty, "
    "not a manufacturer list price.",
    "Specifications are entered by Kaspi/sellers; some are missing or contain "
    "obvious entry errors. Values are stored as published (no correction).",
    "model is derived from the product name because Kaspi has no separate model field.",
    "wifi is taken from the 'Управление с мобильного устройства' (smartphone control) "
    "feature when no explicit Wi-Fi feature exists.",
    "Requests were limited to one every 10 seconds (robots.txt Crawl-delay), which "
    "limits how many products can be collected in a reasonable time.",
    "The product collection did not follow the robots.txt 'Visit-time: 0400-0845' "
    "directive (non-standard), by project decision. Seller counts for the first 1,000 "
    "products were collected inside that window (2026-12-01); those for the other 827 were "
    "collected outside it (night of 2026-12-03), also by project decision. The 10-second "
    "Crawl-delay was always kept.",
    "Data come from two collection days: 1,000 products on 2026-11-30 and 827 on 2026-12-03 "
    "(see scraped_at). Prices of the two groups are from different days.",
    "sellers_count was collected in a separate pass after the product data, so it can "
    "differ by up to about a day from the price snapshot.",
    "warranty_months is always null: Kaspi does not publish warranty for this category.",
    "Operating temperature columns come from 'Диапазон поддерживаемых температур'; a few "
    "sellers entered the thermostat setpoint range (e.g. 16-32) there instead.",
    "The dataset covers the whole Almaty catalog for the filters (1,834 products listed on "
    "2026-12-03). A few products listed on 2026-11-30 had left the catalog by then; they stay "
    "in the data, and products that appeared or disappeared between the days may be missing.",
    "Product selection relies on Kaspi's own catalog filters (Type = split system, "
    "Installation method = wall-mounted) plus name keyword and refrigerant (R 404A) "
    "exclusions; 9 cold-room refrigeration units were removed this way.",
]


def basic_validation(frame: pd.DataFrame) -> dict[str, Any]:
    """Return the dataset summary required by Step 6 of the task."""
    scraped = pd.to_datetime(frame["scraped_at"], errors="coerce", utc=True) if "scraped_at" in frame else None
    prices = pd.to_numeric(frame.get("price_kzt"), errors="coerce") if "price_kzt" in frame else None
    unique_products = int(frame["product_id"].nunique()) if "product_id" in frame else 0
    return {
        "total_products": int(len(frame)),
        "unique_products": unique_products,
        "duplicate_products": int(len(frame) - unique_products),
        "number_of_columns": int(frame.shape[1]),
        "missing_values_by_column": {col: int(n) for col, n in frame.isna().sum().items()},
        "prices_collected": int(prices.notna().sum()) if prices is not None else 0,
        "collection_started_utc": scraped.min().isoformat() if scraped is not None and scraped.notna().any() else None,
        "collection_finished_utc": scraped.max().isoformat() if scraped is not None and scraped.notna().any() else None,
    }


def pilot_checks(frame: pd.DataFrame) -> dict[str, bool]:
    """Structural checks used to approve the pilot (and re-run on the full data).

    Each check returns ``True`` when it passes.
    """
    checks: dict[str, bool] = {}
    checks["has_rows"] = len(frame) > 0
    checks["expected_columns_in_order"] = list(frame.columns) == config.ALL_COLUMNS
    checks["product_ids_unique"] = bool(frame["product_id"].is_unique) if len(frame) else False
    names = frame["name"].astype("string").str.strip()
    checks["names_present"] = bool(names.notna().all() and (names != "").all())
    prices = pd.to_numeric(frame["price_kzt"], errors="coerce")
    checks["prices_positive_when_present"] = bool((prices.dropna() > 0).all())
    checks["urls_contain_product_id"] = bool(
        all(str(pid) in str(url) for pid, url in zip(frame["product_id"], frame["product_url"]))
    )
    # Missing values must be real nulls, not placeholder strings.
    text_values = frame.select_dtypes(include=["object", "string"]).astype("string")
    placeholders = text_values.isin(["", "None", "nan", "null", "NaN"]).sum().sum()
    checks["no_placeholder_strings_for_missing"] = bool(placeholders == 0)
    checks["all_wall_mounted"] = bool(
        frame["installation_type"].dropna().str.lower().eq(config.REQUIRED_INSTALLATION_TYPE).all()
    )
    checks["all_split_systems"] = bool(
        frame["conditioner_type"].dropna().str.lower().eq(config.REQUIRED_CONDITIONER_TYPE).all()
    )
    checks["city_is_almaty"] = bool(frame["city"].eq(config.CITY_NAME).all())
    return checks
