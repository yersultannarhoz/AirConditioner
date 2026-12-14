# Data Dictionary — `data/processed/` (Week 13)

Both files are created by `notebooks/03_preprocessing.ipynb` (`src/preprocessing.py`) from `data/raw/air_conditioners_raw.csv`, which is not changed. Every rule and the number of rows it changed are listed in `reports/preprocessing_report.json`.

**Rows:** 1,824 of 1,827. Dropped: 2 Polair cold-room refrigeration units and 1 listing at 14,999 KZT with contradictory specifications.
**Missing values:** none. Every imputed column has an indicator (see below).

## `air_conditioners_clean.csv`: readable clean table (64 columns)

Columns kept from the raw data have the meaning given in `reports/data_dictionary.md`, with these changes:

| Column | Change |
|---|---|
| `cooling_capacity_btu` | values entered in thousands (×1000) or in watts (×3.412) rescaled; impossible values (outside 5,000–40,000 BTU or not matching the room area) and gaps → room area × 343 BTU/m² (median) |
| `cooling_power_w` | kW rescaled; values outside 0.7–1.3× the capacity in W and gaps → capacity × 0.293 |
| `heating_power_w` | kW rescaled; outside 0.6–1.8× capacity → NaN; no heating mode → 0; other gaps → median of the capacity band |
| `cooling_consumption_w`, `heating_consumption_w` | kW rescaled; capacity/consumption outside 2–6 → NaN; heating 0 when there is no heating mode; gaps → median of capacity band × inverter |
| `noise_level_db` | outside 15–70 dB → NaN; gaps → overall mean |
| `min_operating_temp_c`, `max_operating_temp_c` | thermostat setpoint ranges (lower bound > 10 °C), negative or > 55 °C maxima → NaN; gaps → median by inverter |
| `rating` | 0 ("not rated") → median of rated products (5.0); see `has_rating` |
| `inverter`, `wifi`, `dehumidification`, `heating_supported`, `installation_kit` | 0/1. Inverter first taken from the name ("inverter" / "on/off"); remaining gaps → 0 ("not advertised") |
| `energy_efficiency_class` | 7 gaps → mode "A" |
| `refrigerant` | normalised to `R32`, `R410A`, `other`, `unknown` |
| `country_of_origin` | gaps → `unknown` |
| `scraped_date` | collection date in Almaty time (replaces `scraped_at`) |

Dropped columns: `warranty_months` (always empty), `conditioner_type`, `installation_type`, `city` (constant), `raw_specifications` (useful values extracted), `scraped_at`.

### Indicator columns (1 = value was missing or invalid and has been filled)

`capacity_imputed`, `inverter_missing`, `wifi_missing`, `dehumidification_missing`, `heating_power_w_missing`, `heating_consumption_w_missing`, `cooling_consumption_w_missing`, `noise_level_db_missing`, `min_operating_temp_c_missing`, `max_operating_temp_c_missing`, `max_pipe_length_m_missing`, `outdoor_unit_weight_kg_missing`; `has_rating` is the reverse (1 = the product has a real rating).

### New columns

| Column | Type | Definition |
|---|---|---|
| `log_price` | float | ln(`price_kzt`), the modelling target |
| `capacity_kw` | float | capacity × 0.293 / 1000 |
| `btu_per_m2` | float | capacity / room area |
| `eer` | float | capacity in W / cooling consumption in W (energy efficiency ratio) |
| `energy_class_rank` | int | D=1, C=2, B=3, A=4, A+=5, A++=6, A+++=7 |
| `operating_temp_range_c` | float | max − min operating temperature |
| `low_temp_heating` | 0/1 | heating mode and minimum operating temperature ≤ −15 °C |
| `max_pipe_length_m` | float | "Максимальная длина коммуникаций" from `raw_specifications`; gaps → capacity-band median |
| `outdoor_unit_weight_kg` | float | "Вес внешнего блока" from `raw_specifications`; gaps → capacity-band median |
| `n_specifications` | int | number of specifications on the product page |
| `n_extra_functions` | int | items listed in "Дополнительные режимы" + "Другие функции и особенности" |
| `kit_in_name` | 0/1 | name mentions an installation kit or copper piping |
| `gift_in_name` | 0/1 | name bundles another appliance (kettle, microwave, vacuum cleaner, smart speaker) |
| `log_reviews` | float | ln(1 + `reviews_count`) |
| `multi_seller` | 0/1 | `sellers_count` > 1 |
| `brand_product_count` | int | number of products of the brand (frequency encoding) |
| `brand_group` | string | brand if it has ≥ 20 products, else `Other` (22 brands + Other) |
| `country_group` | string | `china`, `other`, `unknown` |
| `color_group` | string | `white`, `black`, `grey_silver`, `other` |
| `btu_class` | string | nominal capacity class as in Week 12 (7000 … 24000, other) |
| `capacity_band` | string | `<=8k`, `9k`, `12k`, `18k`, `24k`, `>=28k` BTU (used for group-wise imputation and one-hot) |
| `second_collection_day` | 0/1 | collected on 2026-12-03 (otherwise 2026-11-30) |
| `price_outlier` | 0/1 | log(price) outside the IQR fences (above ~935,000 KZT). **Computed from the target: not a feature.** |

## `air_conditioners_model_ready.csv`: numeric table (88 columns)

* `product_id`, `price_outlier`: identifiers / sample flag, not features.
* `price_kzt`, `log_price`: targets.
* 21 numeric features, 11 binary features and the 12 indicator columns listed above (`NUMERIC_FEATURES`, `BINARY_FEATURES` in `src/preprocessing.py`).
* One-hot columns (`pd.get_dummies`) for `brand_group`, `refrigerant`, `country_group`, `color_group`, `capacity_band`.

`cooling_power_w` and `capacity_kw` are left out because they repeat the capacity. Nothing is scaled: imputers, the encoder and scalers are fitted on the training split in Week 14.
