"""Unit tests for src/parser.py.

The fixtures below mimic the structure observed on Kaspi.kz (listing API
response and the JSON embedded in product pages). They are test inputs only
and are never written to the dataset.
"""

import json

import pytest

from src import config, parser


def make_product_html(product_data: dict) -> str:
    """Wrap product JSON the same way Kaspi's product page does."""
    return (
        "<html><head><script>window.x = 1;</script></head><body><script>\n"
        f"    BACKEND.components.item = {json.dumps(product_data, ensure_ascii=False)}\n"
        "    </script><script>window.y = {};</script></body></html>"
    )


def feature(code, name, value, original):
    return {"code": code, "name": name, "featureValues": [{"value": value, "originalValue": original}]}


SAMPLE_PRODUCT = {
    "card": {"id": "1001", "title": "Кондиционер TestBrand AB-12 &#43; Wi-Fi белый",
             "price": 210900, "rating": 4.8, "reviewsQuantity": 7},
    "specifications": [
        {"code": "Air conditioners*General characteristics", "name": "Общие характеристики", "features": [
            feature("air conditioners*type", "Тип", "сплит-система", "сплит-система"),
            feature("air conditioners*installation method", "Способ установки", "настенный", "настенный"),
            feature("air conditioners*inverter #smooth power adjustment#", "Инвертор", "true", True),
            feature("air conditioners*basic modes", "Основные режимы", "охлаждение / обогрев", "охлаждение / обогрев"),
            feature("air conditioners*cooling capacity", "Охлаждающая способность", "12000 BTU/ч", 12000),
            feature("air conditioners*cooling mode power", "Мощность в режиме охлаждения", "3500 Вт", 3500),
            feature("air conditioners*heating mode power consumption", "Потребляемая мощность при обогреве", "1115 Вт", 1115),
            feature("air conditioners*dry mode", "Режим осушения", "false", False),
            feature("air conditioners*energy efficiency class", "Класс энергоэффективности", "A++", "A++"),
        ]},
        {"code": "Air conditioners*General", "name": "Общее", "features": [
            feature("air conditioners*service area", "Обслуживаемая площадь, кв.м", "36 кв.м", 36),
            feature("air conditioners*maximum noise level", "Максимальный уровень шума", "39 дБ", 39),
            feature("air conditioners*refrigerant type", "Тип хладагента", "R 32", "R 32"),
            feature("air conditioners*cooling/heating modes operation temperature",
                    "Температура для эксплуатации", "от −15 до 43", "от −15 до 43"),
            {"code": "air conditioners*equipment", "name": "Комплектация", "featureValues": [
                {"value": "кондиционер", "originalValue": "кондиционер"},
                {"value": "пульт ДУ", "originalValue": "пульт ДУ"}]},
        ]},
        {"code": "Air conditioners*Control", "name": "Управление", "features": [
            feature("air conditioners*smartphone control", "Управление с мобильного устройства", "true", True),
        ]},
        {"code": "Home equipment*Harakteristiki", "name": "", "features": [
            feature("home equipment*colour", "Цвет", "белый", "белый"),
            feature("home equipment*country", "Страна производства", "Китай", "Китай"),
        ]},
    ],
}

SAMPLE_CARD = {
    "product_id": "1001", "name": "TestBrand AB-12 + Wi-Fi белый", "brand": "TestBrand",
    "price_kzt": 199990, "rating": 5.0, "reviews_count": 120,
    "shop_link": "/p/testbrand-ab-12-1001/?c=750000000",
}


# --- value parsers ---------------------------------------------------------
@pytest.mark.parametrize("value, expected", [
    ("12000 BTU/ч", 12000.0), ("7.5 кг", 7.5), ("2,6 кВт", 2.6), (36, 36.0),
    ("−10", -10.0), ("нет данных", None), (None, None), (True, None),
])
def test_parse_number(value, expected):
    assert parser.parse_number(value) == expected


@pytest.mark.parametrize("value, expected", [
    (True, True), (False, False), ("true", True), ("false", False), ("да", True),
    ("нет", False), (None, None), ("unknown", None),
])
def test_parse_boolean(value, expected):
    assert parser.parse_boolean(value) is expected


@pytest.mark.parametrize("value, expected", [
    ("от −10 до 42", (-10.0, 42.0)), ("от -15 до +43", (-15.0, 43.0)),
    ("до 43", (None, 43.0)), ("от 5", (5.0, None)), ("", (None, None)), (None, (None, None)),
    ("16-32", (16.0, 32.0)), ("-10/&#43;30", (-10.0, 30.0)), ("от -7° до &#43;43°", (-7.0, 43.0)),
    ("-7° ~ 43°", (-7.0, 43.0)),
    ("внутренний блок : 17&#xff5e;32/0&#xff5e;30, наружный блок: -15&#xff5e;50/-20&#xff5e;30", (-20.0, 50.0)),
    ("макс. 46°C, мин. -10°C", (-10.0, 46.0)), ("от +5 до -5", (-5.0, 5.0)),
    ("охлаждение: до 43 °C; обогрев: от -7 до 24 °C", (-7.0, 43.0)),
])
def test_parse_temperature_range(value, expected):
    assert parser.parse_temperature_range(value) == expected


@pytest.mark.parametrize("value, expected", [
    ("12 мес.", 12.0), ("3 года", 36.0), ("1 год", 12.0), (None, None),
])
def test_parse_warranty_months(value, expected):
    assert parser.parse_warranty_months(value) == expected


# --- listing ---------------------------------------------------------------
def test_parse_listing_response_extracts_cards_and_total():
    payload = {"data": {"total": 1798, "cards": [
        {"id": "1", "title": "A", "brand": "X", "unitPrice": 100, "unitSalePrice": 90,
         "rating": 4.5, "reviewsQuantity": 3, "shopLink": "/p/a-1/?c=750000000"},
        {"id": None, "title": "broken card"},
    ]}}
    cards, total = parser.parse_listing_response(payload)
    assert total == 1798
    assert len(cards) == 1
    assert cards[0] == {"product_id": "1", "name": "A", "brand": "X", "price_kzt": 90,
                        "rating": 4.5, "reviews_count": 3, "shop_link": "/p/a-1/?c=750000000"}


def test_parse_listing_response_handles_empty_payload():
    assert parser.parse_listing_response({}) == ([], None)


def test_parse_listing_response_accepts_results_endpoint_list():
    payload = {"data": [{"id": "7", "title": "B", "brand": "Y", "unitPrice": 5, "shopLink": "/p/b-7/"}]}
    cards, total = parser.parse_listing_response(payload)
    assert total is None
    assert [c["product_id"] for c in cards] == ["7"]
    assert cards[0]["price_kzt"] == 5


def test_parse_listing_request_id():
    assert parser.parse_listing_request_id({"data": {"externalSearchQueryInfo": {"queryID": "abc"}}}) == "abc"
    assert parser.parse_listing_request_id({"data": []}) is None


def test_build_product_url_forces_almaty_city():
    url = parser.build_product_url("/p/some-product-1001/?c=999", "1001")
    assert url == f"https://kaspi.kz/shop/p/some-product-1001/?c={config.CITY_ID}"
    assert parser.build_product_url(None, "1001").endswith(f"-1001/?c={config.CITY_ID}")


# --- product page ----------------------------------------------------------
def test_extract_product_json_reads_embedded_object():
    data = parser.extract_product_json(make_product_html(SAMPLE_PRODUCT))
    assert data["card"]["id"] == "1001"
    assert len(data["specifications"]) == 4


@pytest.mark.parametrize("page", [
    "<html>no data</html>",
    "<script>BACKEND.components.item = {broken json</script>",
])
def test_extract_product_json_returns_none_when_missing(page):
    assert parser.extract_product_json(page) is None


def test_flatten_specifications_joins_multi_values():
    flat = parser.flatten_specifications(SAMPLE_PRODUCT["specifications"])
    assert flat["air conditioners*cooling capacity"]["original"] == 12000
    assert flat["air conditioners*equipment"]["value"] == "кондиционер; пульт ДУ"


def test_flatten_specifications_unescapes_html_entities():
    specs = [{"features": [feature("air conditioners*temperature range", "Диапазон", "-10/&#43;30", "-10/&#43;30")]}]
    assert parser.flatten_specifications(specs)["air conditioners*temperature range"]["value"] == "-10/+30"


def test_build_product_record_maps_all_fields():
    record = parser.build_product_record(SAMPLE_CARD, SAMPLE_PRODUCT, None, "2026-11-30T10:00:00+00:00")
    assert list(record) == config.ALL_COLUMNS
    assert record["product_id"] == "1001"
    assert record["price_kzt"] == 199990          # listing price has priority
    assert record["model"] == "AB-12 + Wi-Fi"
    assert record["conditioner_type"] == "сплит-система"
    assert record["installation_type"] == "настенный"
    assert record["inverter"] is True
    assert record["cooling_capacity_btu"] == 12000.0
    assert record["room_area_m2"] == 36.0
    assert record["cooling_power_w"] == 3500.0
    assert record["heating_consumption_w"] == 1115.0
    assert record["energy_efficiency_class"] == "A++"
    assert record["noise_level_db"] == 39.0
    assert record["refrigerant"] == "R 32"
    assert record["wifi"] is True
    assert record["heating_supported"] is True
    assert record["dehumidification"] is False
    assert (record["min_operating_temp_c"], record["max_operating_temp_c"]) == (-15.0, 43.0)
    assert record["country_of_origin"] == "Китай"
    assert record["color"] == "белый"
    assert record["city"] == "Almaty"
    assert json.loads(record["raw_specifications"])["Охлаждающая способность"] == "12000 BTU/ч"


def test_build_product_record_keeps_missing_values_as_none():
    record = parser.build_product_record(SAMPLE_CARD, SAMPLE_PRODUCT, None, "t")
    for column in ("heating_power_w", "cooling_consumption_w", "installation_kit",
                   "warranty_months", "sellers_count"):
        assert record[column] is None


def test_build_product_record_without_product_page_uses_listing_only():
    record = parser.build_product_record(SAMPLE_CARD, None, None, "t")
    assert record["name"] == SAMPLE_CARD["name"]
    assert record["price_kzt"] == 199990
    assert record["cooling_capacity_btu"] is None
    assert record["raw_specifications"] is None


def test_build_product_record_falls_back_to_product_card():
    card = {"product_id": "1001", "name": None, "brand": "TestBrand", "price_kzt": None,
            "rating": None, "reviews_count": None, "shop_link": None}
    record = parser.build_product_record(card, SAMPLE_PRODUCT, 3, "t")
    assert record["name"] == "Кондиционер TestBrand AB-12 + Wi-Fi белый"  # HTML entity decoded
    assert record["model"] == "AB-12 + Wi-Fi"
    assert record["price_kzt"] == 210900
    assert record["sellers_count"] == 3


@pytest.mark.parametrize("name, brand, color, expected", [
    ("Midea AFI-12N8D1 белый", "Midea", "белый", "AFI-12N8D1"),
    ("Кондиционер LG S12EQ", "LG", None, "S12EQ"),
    ("Gree Bora 09 серебристый", "Gree", None, "Bora 09 серебристый"),
    ("CHIGO 150-12K-ONOFF белый + монтажный комплект", "CHIGO", "белый", "150-12K-ONOFF"),
    ("Midea MSAG-09HRN8 + монтажный комплект белый", "Midea", "белый", "MSAG-09HRN8"),
    ("Midea MSAG-12HRFN8 inverter wi-fi белый + монтажный комплект", "Midea", "белый",
     "MSAG-12HRFN8 inverter wi-fi"),
    (None, "X", None, None),
])
def test_extract_model(name, brand, color, expected):
    assert parser.extract_model(name, brand, color) == expected


def test_parse_sellers_count():
    assert parser.parse_sellers_count({"offersCount": 6, "total": 6}) == 6
    assert parser.parse_sellers_count({"total": 2}) == 2
    assert parser.parse_sellers_count({}) is None


# --- scope -----------------------------------------------------------------
@pytest.mark.parametrize("overrides, excluded", [
    ({}, False),
    ({"name": "Midea внутренний блок MSAG-09"}, True),
    ({"name": "Мобильный кондиционер Ballu"}, True),
    ({"name": "Полупромышленный кондиционер X"}, True),
    ({"conditioner_type": "моноблок"}, True),
    ({"installation_type": "кассетный"}, True),
    ({"conditioner_type": None, "installation_type": None}, False),
    ({"refrigerant": "R 404A"}, True),
    ({"refrigerant": "R404A"}, True),
    ({"refrigerant": "R 32"}, False),
])
def test_get_exclusion_reason(overrides, excluded):
    record = {"name": "Midea AFI-12 белый", "conditioner_type": "сплит-система",
              "installation_type": "настенный", **overrides}
    assert (parser.get_exclusion_reason(record) is not None) is excluded


def test_refresh_derived_fields_reparses_temperature():
    raw = {"Диапазон поддерживаемых температур": "макс. 46°C, мин. -10°C"}
    record = {"min_operating_temp_c": 46.0, "max_operating_temp_c": -10.0,
              "raw_specifications": json.dumps(raw, ensure_ascii=False)}
    refreshed = parser.refresh_derived_fields(record)
    assert (refreshed["min_operating_temp_c"], refreshed["max_operating_temp_c"]) == (-10.0, 46.0)
    assert record["min_operating_temp_c"] == 46.0  # input is not modified
    assert parser.refresh_derived_fields({"raw_specifications": None}) == {"raw_specifications": None}
