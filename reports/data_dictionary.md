# Data Dictionary — `data/raw/air_conditioners_raw.csv`

**Source:** Kaspi.kz, category "Кондиционеры", city Almaty (Kaspi city id `750000000`, delivery zone `Magnum_ZONE1`).
**Scope:** Kaspi catalog filters *Тип = сплит-система* and *Способ установки = настенный*, plus exclusions by name keyword and by refrigerant R 404A, which only cold-room refrigeration units use (see `src/config.py`).
**Unit of observation:** one row = one unique Kaspi product (`product_id`).
**Encoding:** UTF-8. **Missing values:** empty cells (null). Nothing is imputed.

Source codes are Kaspi specification feature codes as they appear in the JSON embedded in the product page (`BACKEND.components.item.specifications[].features[].code`).

## Product information

| Column | Type | Description | Source |
|---|---|---|---|
| `product_id` | string | Kaspi product id (SKU). Unique key. | listing API `cards[].id` |
| `name` | string | Product title as shown in the catalog (Russian) | listing API `cards[].title` |
| `brand` | string | Manufacturer brand | listing API `cards[].brand` |
| `model` | string | Name without the word "Кондиционер", the brand and the trailing colour. **Derived**: Kaspi has no separate model field. | derived from `name`, `brand`, `color` |
| `price_kzt` | integer | Lowest current offer price in Almaty, KZT | listing API `cards[].unitSalePrice` (fallback: product page `card.price`) |
| `rating` | float | Average customer rating, 0–5 | listing API `cards[].rating` |
| `reviews_count` | integer | Number of customer reviews | listing API `cards[].reviewsQuantity` |
| `sellers_count` | integer | Number of sellers offering the product in Almaty | offers API `offersCount`, collected in a separate `--sellers-only` pass |
| `product_url` | string | Absolute product page URL with `?c=750000000` (Almaty) | built from `cards[].shopLink` |

## Technical specifications

| Column | Type | Unit | Description | Kaspi feature code(s) |
|---|---|---|---|---|
| `conditioner_type` | string | – | Type, e.g. `сплит-система` | `air conditioners*type` |
| `installation_type` | string | – | Installation method, e.g. `настенный` | `air conditioners*installation method` |
| `inverter` | bool | – | Inverter compressor (smooth power control) | `air conditioners*inverter #smooth power adjustment#` |
| `cooling_capacity_btu` | float | BTU/h | Cooling capacity | `air conditioners*cooling capacity` |
| `room_area_m2` | float | m² | Recommended (serviced) room area | `air conditioners*service area` |
| `cooling_power_w` | float | W | Output power in cooling mode | `air conditioners*cooling mode power` |
| `heating_power_w` | float | W | Output power in heating mode | `air conditioners*heating mode power` |
| `cooling_consumption_w` | float | W | Power consumption in cooling mode | `air conditioners*cooling mode power consumption` |
| `heating_consumption_w` | float | W | Power consumption in heating mode | `air conditioners*heating mode power consumption` |
| `energy_efficiency_class` | string | – | Energy class (A+++ … F) | `air conditioners*energy efficiency class` |
| `noise_level_db` | float | dB | Maximum noise level of the indoor unit | `air conditioners*maximum noise level` |
| `refrigerant` | string | – | Refrigerant type, e.g. `R 32` | `air conditioners*refrigerant type` |
| `wifi` | bool | – | Wi-Fi / smartphone control | `air conditioners*wi-fi`, else `air conditioners*smartphone control` |
| `heating_supported` | bool | – | `True` if the basic modes include "обогрев" (heating). **Derived.** | `air conditioners*basic modes` |
| `dehumidification` | bool | – | Dry (dehumidification) mode | `air conditioners*dry mode` |
| `installation_kit` | bool | – | Installation kit included | `air conditioners*installation` |
| `min_operating_temp_c` | float | °C | Lower bound of the supported temperature range (outdoor unit range when both units are given) | `air conditioners*temperature range`, else `air conditioners*cooling/heating modes operation temperature` |
| `max_operating_temp_c` | float | °C | Upper bound of the same range | same features |
| `warranty_months` | float | months | Warranty; years are converted to months. **Kaspi does not publish warranty for this category, so the column is always null.** It is kept to follow the required schema. | `home equipment*warranty`, `air conditioners*warranty` |
| `country_of_origin` | string | – | Country of production | `home equipment*country` |
| `color` | string | – | Colour | `home equipment*colour` |

## Metadata and raw data

| Column | Type | Description |
|---|---|---|
| `city` | string | Always `Almaty` |
| `scraped_at` | string (ISO 8601, UTC) | Time the product page was downloaded |
| `raw_specifications` | string (JSON) | All specifications of the product page as `{"Russian feature name": "display value"}`, kept unchanged for later stages |

## Notes

* Booleans are stored as `True` / `False`. Numbers keep the value the seller published, even when it is obviously wrong. Cleaning is part of Week 13.
* **Temperature columns.** Two Kaspi features describe temperatures. In the pilot, "Температура для эксплуатации…" often had impossible maxima (88, 154, 165 °C), while "Диапазон поддерживаемых температур" was consistent (usually "от −10 до 42"). The second feature is therefore used first. Some sellers enter the thermostat setpoint range there instead (e.g. "16-32"); such values are kept as published. Both original texts are in `raw_specifications`. Sellers also write the bounds in any order ("макс. 46°C, мин. -10°C") or per mode ("охлаждение: до 43; обогрев: от -7 до 24"), so the minimum is the lowest number in the text and the maximum is the highest. A lone "до 43" fills only the maximum.
* HTML entities in Kaspi values (e.g. `&#43;` for `+`) are decoded.
* A null in a specification column means the product page does not publish that feature. It does not mean "no" or zero.
