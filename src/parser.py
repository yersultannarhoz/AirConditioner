"""Parsing functions: turn raw Kaspi.kz responses into flat product records.

This module performs no network requests. Every function receives data that
was already downloaded (JSON or HTML text) and returns plain Python objects,
which keeps the logic easy to test and to reason about.
"""

from __future__ import annotations

import html
import json
import re
from typing import Any

from bs4 import BeautifulSoup

from src import config

# Marker of the JavaScript assignment that embeds the product data in the
# server-rendered product page: ``BACKEND.components.item = {...}``.
PRODUCT_JSON_MARKER = "BACKEND.components.item"

# Mapping "output column" -> list of Kaspi specification feature codes
# (lower-case). The first code that exists on the product page is used.
SPEC_FEATURE_CODES: dict[str, list[str]] = {
    "conditioner_type": ["air conditioners*type"],
    "installation_type": ["air conditioners*installation method"],
    "inverter": ["air conditioners*inverter #smooth power adjustment#"],
    "cooling_capacity_btu": ["air conditioners*cooling capacity"],
    "room_area_m2": ["air conditioners*service area"],
    "cooling_power_w": ["air conditioners*cooling mode power"],
    "heating_power_w": ["air conditioners*heating mode power"],
    "cooling_consumption_w": ["air conditioners*cooling mode power consumption"],
    "heating_consumption_w": ["air conditioners*heating mode power consumption"],
    "energy_efficiency_class": ["air conditioners*energy efficiency class"],
    "noise_level_db": ["air conditioners*maximum noise level"],
    "refrigerant": ["air conditioners*refrigerant type"],
    "wifi": ["air conditioners*wi-fi", "air conditioners*smartphone control"],
    "basic_modes": ["air conditioners*basic modes"],
    "dehumidification": ["air conditioners*dry mode"],
    "installation_kit": ["air conditioners*installation"],
    # "Диапазон поддерживаемых температур" is used first: in the pilot it was
    # consistent (e.g. "от −10 до 42"), while the operation-temperature feature
    # often contained impossible maxima (88, 154, 165 °C).
    "operating_temperature": [
        "air conditioners*temperature range",
        "air conditioners*cooling/heating modes operation temperature",
    ],
    "warranty": ["home equipment*warranty", "air conditioners*warranty", "warranty"],
    "country_of_origin": ["home equipment*country", "air conditioners*country"],
    "color": ["home equipment*colour", "air conditioners*colour"],
}

NUMERIC_COLUMNS = {
    "cooling_capacity_btu", "room_area_m2", "cooling_power_w", "heating_power_w",
    "cooling_consumption_w", "heating_consumption_w", "noise_level_db",
}
INSTALLATION_KIT_PATTERN = re.compile(
    r"\s*(?:\+|с|и)?\s*(?:монтажн\w*\s+комплект\w*|комплект\w*\s+(?:для\s+)?монтаж\w*)",
    flags=re.IGNORECASE,
)
BOOLEAN_COLUMNS = {"inverter", "wifi", "dehumidification", "installation_kit"}
TEXT_COLUMNS = {
    "conditioner_type", "installation_type", "energy_efficiency_class",
    "refrigerant", "country_of_origin", "color",
}

# A minus sign counts only when it is not directly preceded by a digit, so that
# "16-32" is read as 16 and 32 (a range), while "от −10" is read as -10.
_NUMBER_PATTERN = re.compile(r"(?:(?<!\d)[-−–])?\d+(?:[.,]\d+)?")


# ---------------------------------------------------------------------------
# Small value parsers
# ---------------------------------------------------------------------------
def parse_number(value: Any) -> float | None:
    """Extract the first number from a value such as ``"12000 BTU/ч"``.

    Numeric inputs are returned as ``float``; text without digits returns
    ``None``. Both the ASCII hyphen and the Unicode minus sign are accepted.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = _NUMBER_PATTERN.search(str(value).replace(" ", " "))
    if match is None:
        return None
    number_text = match.group(0).replace(",", ".").replace("−", "-").replace("–", "-")
    return float(number_text)


def parse_boolean(value: Any) -> bool | None:
    """Convert Kaspi boolean feature values (``True``, ``"true"``, ``"да"``) to bool."""
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "да", "есть", "yes"}:
        return True
    if text in {"false", "нет", "no"}:
        return False
    return None


def parse_temperature_range(value: Any) -> tuple[float | None, float | None]:
    """Parse ranges such as ``"от −10 до 42"`` into ``(-10.0, 42.0)``.

    If only one number is present, it is returned as the minimum and the
    maximum is ``None``. The raw text stays available in ``raw_specifications``.
    """
    if value is None:
        return None, None
    text = html.unescape(str(value)).replace("\u00a0", " ")
    # Some sellers give both units ("внутренний блок: 17~32, наружный блок: -15~50");
    # the outdoor unit range is the operating range of the system.
    outdoor_position = text.lower().find("наружн")
    if outdoor_position != -1:
        text = text[outdoor_position:]
    numbers = _NUMBER_PATTERN.findall(text)
    parsed = [float(n.replace(",", ".").replace("−", "-").replace("–", "-")) for n in numbers]
    if not parsed:
        return None, None
    if len(parsed) == 1:
        # "до 43" / "макс. 43" is an upper bound; anything else is a lower bound.
        if re.search(r"(?:\bдо|макс)\D*$", text[: text.find(numbers[0])].lower()):
            return None, parsed[0]
        return parsed[0], None
    # Sellers write the bounds in any order ("макс. 46, мин. -10") or per mode
    # ("охлаждение: до 43; обогрев: от -7 до 24"), so take the overall range.
    return min(parsed), max(parsed)


# Russian display names of the temperature features, in priority order. They
# are used to re-parse records saved in the checkpoint (which keep only
# ``raw_specifications``) when the parsing rules change.
TEMPERATURE_FEATURE_NAMES = (
    "Диапазон поддерживаемых температур",
    "Температура для эксплуатации кондиционера в режиме охлаждения / обогрева",
)


def parse_warranty_months(value: Any) -> float | None:
    """Convert warranty text to months (``"3 года"`` -> 36, ``"12 мес."`` -> 12)."""
    number = parse_number(value)
    if number is None:
        return None
    text = str(value).lower()
    if any(word in text for word in ("год", "лет", "year")):
        return number * 12
    return number


# ---------------------------------------------------------------------------
# Listing (catalog) API
# ---------------------------------------------------------------------------
def parse_listing_response(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], int | None]:
    """Extract product cards and the total product count from a listing response.

    Handles both listing endpoints: ``pl/filters`` returns
    ``{"data": {"cards": [...], "total": N}}`` and ``pl/results`` returns
    ``{"data": [...]}`` without a total. Returns a list of compact card
    dictionaries and the ``total`` (``None`` if absent).
    """
    data = payload.get("data") or {}
    raw_cards = data if isinstance(data, list) else (data.get("cards") or [])
    total = None if isinstance(data, list) else data.get("total")
    cards = []
    for card in raw_cards:
        product_id = card.get("id")
        if not product_id:
            continue
        cards.append({
            "product_id": str(product_id),
            "name": card.get("title"),
            "brand": card.get("brand"),
            "price_kzt": card.get("unitSalePrice", card.get("unitPrice")),
            "rating": card.get("rating"),
            "reviews_count": card.get("reviewsQuantity"),
            "shop_link": card.get("shopLink"),
        })
    return cards, total


def parse_listing_request_id(payload: dict[str, Any]) -> str | None:
    """Return the search request id of page 0, needed to request further pages."""
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    return (data.get("externalSearchQueryInfo") or {}).get("queryID")


def build_product_url(shop_link: str | None, product_id: str) -> str:
    """Build an absolute product URL that always points to the Almaty catalog."""
    if shop_link:
        path = shop_link.split("?", 1)[0]
        return f"{config.SHOP_URL}{path}?c={config.CITY_ID}"
    return f"{config.SHOP_URL}/p/-{product_id}/?c={config.CITY_ID}"


# ---------------------------------------------------------------------------
# Product page
# ---------------------------------------------------------------------------
def extract_product_json(page_html: str) -> dict[str, Any] | None:
    """Return the JSON object embedded as ``BACKEND.components.item`` in the page.

    BeautifulSoup locates the ``<script>`` tag that contains the marker. The
    object starts at the first ``{`` after the marker; ``raw_decode`` reads
    exactly one JSON value and ignores the JavaScript that follows it.
    """
    soup = BeautifulSoup(page_html, "html.parser")
    script = soup.find("script", string=lambda text: bool(text) and PRODUCT_JSON_MARKER in text)
    if script is None:
        return None
    script_text = script.string or ""
    marker_position = script_text.find(PRODUCT_JSON_MARKER)
    start = script_text.find("{", marker_position)
    if start == -1:
        return None
    try:
        product_data, _ = json.JSONDecoder().raw_decode(script_text[start:])
    except json.JSONDecodeError:
        return None
    return product_data if isinstance(product_data, dict) else None


def flatten_specifications(specifications: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Flatten Kaspi specification groups into ``{feature_code: feature_info}``.

    ``feature_info`` keeps the Russian display name, the display text
    (``"12000 BTU/ч"``) and the machine value (``12000``). Multi-valued
    features are joined with ``"; "``.
    """
    flat: dict[str, dict[str, Any]] = {}
    for group in specifications or []:
        for feature in group.get("features") or []:
            code = (feature.get("code") or "").strip().lower()
            values = feature.get("featureValues") or []
            if not code or not values:
                continue
            # Kaspi stores some characters as HTML entities ("&#43;" for "+").
            display_values = [html.unescape(str(v.get("value"))) for v in values
                              if v.get("value") is not None]
            original_values = [v.get("originalValue") for v in values]
            flat[code] = {
                "name": feature.get("name") or code,
                "value": "; ".join(display_values) if display_values else None,
                "original": original_values[0] if len(original_values) == 1 else original_values,
            }
    return flat


def _find_feature(flat_specs: dict[str, dict[str, Any]], column: str) -> dict[str, Any] | None:
    for code in SPEC_FEATURE_CODES.get(column, []):
        if code in flat_specs:
            return flat_specs[code]
    return None


def map_specifications(flat_specs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Map flattened Kaspi features onto the English specification columns.

    Missing features become ``None``; nothing is guessed.
    """
    mapped: dict[str, Any] = {column: None for column in config.SPECIFICATION_COLUMNS}

    for column in NUMERIC_COLUMNS:
        feature = _find_feature(flat_specs, column)
        if feature:
            original = feature["original"]
            mapped[column] = parse_number(original) if not isinstance(original, list) else None
            if mapped[column] is None:
                mapped[column] = parse_number(feature["value"])

    for column in BOOLEAN_COLUMNS:
        feature = _find_feature(flat_specs, column)
        if feature:
            mapped[column] = parse_boolean(feature["original"])

    for column in TEXT_COLUMNS:
        feature = _find_feature(flat_specs, column)
        if feature:
            mapped[column] = feature["value"]

    basic_modes = _find_feature(flat_specs, "basic_modes")
    if basic_modes and basic_modes["value"]:
        mapped["heating_supported"] = "обогрев" in basic_modes["value"].lower()

    temperature = _find_feature(flat_specs, "operating_temperature")
    if temperature:
        mapped["min_operating_temp_c"], mapped["max_operating_temp_c"] = (
            parse_temperature_range(temperature["value"])
        )

    warranty = _find_feature(flat_specs, "warranty")
    if warranty:
        mapped["warranty_months"] = parse_warranty_months(warranty["value"])

    return mapped


def extract_model(name: str | None, brand: str | None, color: str | None) -> str | None:
    """Derive the model designation from the product name.

    Kaspi has no separate "model" field, so the model is the product name
    without the leading word "Кондиционер", the brand, the colour (when known
    from the specifications) and the "+ монтажный комплект" suffix.
    """
    if not name:
        return None
    model = re.sub(r"^\s*кондиционер\s+", "", name, flags=re.IGNORECASE).strip()
    if brand and model.lower().startswith(brand.lower()):
        model = model[len(brand):].strip()
    model = INSTALLATION_KIT_PATTERN.sub(" ", model)
    if color:
        model = re.sub(rf"(?<!\w){re.escape(color)}(?!\w)", " ", model, flags=re.IGNORECASE)
    model = re.sub(r"\s+", " ", model).strip(" +,")
    return model or None


def build_product_record(
    card: dict[str, Any],
    product_data: dict[str, Any] | None,
    sellers_count: int | None,
    scraped_at: str,
) -> dict[str, Any]:
    """Combine listing card, product page data and seller count into one row.

    Listing values (price, rating, reviews) are used first because they come
    from the Almaty catalog; product page values are used as a fallback.
    """
    product_card = (product_data or {}).get("card") or {}
    flat_specs = flatten_specifications((product_data or {}).get("specifications"))
    specs = map_specifications(flat_specs)

    name = card.get("name") or html.unescape(product_card.get("title") or "") or None
    brand = card.get("brand")
    product_id = str(card["product_id"])

    record: dict[str, Any] = {
        "product_id": product_id,
        "name": name,
        "brand": brand,
        "model": extract_model(name, brand, specs.get("color")),
        "price_kzt": card.get("price_kzt") if card.get("price_kzt") is not None else product_card.get("price"),
        "rating": card.get("rating") if card.get("rating") is not None else product_card.get("rating"),
        "reviews_count": (
            card.get("reviews_count")
            if card.get("reviews_count") is not None
            else product_card.get("reviewsQuantity")
        ),
        "sellers_count": sellers_count,
        "product_url": build_product_url(card.get("shop_link"), product_id),
    }
    record.update(specs)
    record["city"] = config.CITY_NAME
    record["scraped_at"] = scraped_at
    # Original specifications ("Russian name" -> "display value") for later stages.
    raw_specs = {info["name"]: info["value"] for info in flat_specs.values()}
    record["raw_specifications"] = json.dumps(raw_specs, ensure_ascii=False) if raw_specs else None
    return {column: record.get(column) for column in config.ALL_COLUMNS}


def parse_sellers_count(payload: dict[str, Any]) -> int | None:
    """Return the number of sellers (``offersCount``) from the offers API response."""
    count = payload.get("offersCount", payload.get("total"))
    return int(count) if isinstance(count, (int, float)) else None


# ---------------------------------------------------------------------------
# Scope filtering
# ---------------------------------------------------------------------------
def get_exclusion_reason(record: dict[str, Any]) -> str | None:
    """Return why a record is outside the project scope, or ``None`` if it is in scope.

    Scope: residential wall-mounted split systems. A record is excluded when
    its specifications contradict this (e.g. type is not a split system) or
    when its name contains a keyword of an excluded product group.
    """
    name = (record.get("name") or "").lower()
    for keyword in config.EXCLUDED_NAME_KEYWORDS:
        if keyword in name:
            return f"name contains '{keyword}'"
    refrigerant = (record.get("refrigerant") or "").upper().replace(" ", "")
    for excluded in config.EXCLUDED_REFRIGERANTS:
        if refrigerant == excluded.upper().replace(" ", ""):
            return f"refrigeration unit (refrigerant {excluded})"
    conditioner_type = record.get("conditioner_type")
    if conditioner_type and conditioner_type.lower() != config.REQUIRED_CONDITIONER_TYPE:
        return f"conditioner_type is '{conditioner_type}'"
    installation_type = record.get("installation_type")
    if installation_type and installation_type.lower() != config.REQUIRED_INSTALLATION_TYPE:
        return f"installation_type is '{installation_type}'"
    return None


def refresh_derived_fields(record: dict[str, Any]) -> dict[str, Any]:
    """Re-apply the current parsing rules to a saved record without re-downloading.

    Only fields that can be derived from ``raw_specifications`` are refreshed
    (currently the operating temperature range). Returns a new dict.
    """
    refreshed = dict(record)
    raw = record.get("raw_specifications")
    if not raw:
        return refreshed
    try:
        specs = json.loads(raw)
    except (TypeError, ValueError):
        return refreshed
    for feature_name in TEMPERATURE_FEATURE_NAMES:
        if specs.get(feature_name):
            refreshed["min_operating_temp_c"], refreshed["max_operating_temp_c"] = (
                parse_temperature_range(specs[feature_name])
            )
            break
    return refreshed
