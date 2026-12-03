"""Build notebooks/01_data_scraping.ipynb.

Usage (from the project root, with the venv):
    python tools/build_notebook.py notebooks/01_data_scraping.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_scraping.ipynb
"""
import sys
from pathlib import Path

import nbformat as nbf

out_path = Path(sys.argv[1])
cells = []
md = lambda text: cells.append(nbf.v4.new_markdown_cell(text.strip()))
code = lambda text: cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
# Week 11 — Data Scraping with Python
## Air Conditioner Market Analysis and Price Prediction in Kazakhstan

This notebook documents how the raw dataset `data/raw/air_conditioners_raw.csv` was collected from Kaspi.kz: which source was chosen and why, how the website was analysed, which tools were selected, how the scraper works, and how the collected data was validated.

The collection logic lives in the `src/` package; this notebook imports and explains it rather than duplicating it.
""")

md("""
## 1. Project introduction

Air conditioners are a fast-growing household appliance category in Kazakhstan. Summers in Almaty, Shymkent and Turkestan are hot, and more households buy cooling equipment every year. Prices for apparently similar devices differ a lot. They depend on brand, cooling capacity, inverter technology, energy efficiency class, noise level and other features.

The project runs over five weeks:

| Week | Stage |
|---|---|
| **11** | **Data scraping (this notebook)** |
| 12 | Visualisation with Matplotlib and Seaborn |
| 13 | Data preprocessing |
| 14 | Machine learning with scikit-learn |
| 15 | Final project |

The dataset collected here is the foundation for all later stages, so its correctness and documentation matter more than its size.
""")

md("""
## 2. Project objectives

1. Collect real product data on residential wall-mounted split-system air conditioners sold in Almaty.
2. Store one row per unique product, with product information, technical specifications and collection metadata, in a UTF-8 CSV file.
3. Collect only what the site allows: follow robots.txt, limit the request rate and never fabricate values.
4. Make the process reproducible, resumable and testable.
5. Document data quality: completeness, duplicates and known limitations.
""")

md("""
## 3. Research questions

The dataset is designed to answer the following questions in Weeks 12–15:

1. **RQ1.** How are air conditioner prices distributed in Almaty, and how do they differ between brands?
2. **RQ2.** Which technical characteristics (cooling capacity, room area, inverter, energy class, noise level, Wi-Fi) are most strongly associated with price?
3. **RQ3.** How large is the price premium for inverter models and for higher energy efficiency classes?
4. **RQ4.** Do popularity indicators (rating, number of reviews, number of sellers) relate to price?
5. **RQ5.** Can a regression model predict the price of an air conditioner from its technical characteristics, and how accurately?
""")

md("""
## 4. Data source selection and justification

**Selected source:** [Kaspi.kz — Кондиционеры, Almaty](https://kaspi.kz/shop/almaty/c/air%20conditioners/)

| Criterion | Why Kaspi.kz |
|---|---|
| Market coverage | Kaspi.kz is the largest e-commerce marketplace in Kazakhstan. The category contains about 2,600 air conditioners from more than 150 brands and 250 sellers, which makes it the best available proxy for the local market. |
| Local prices | Prices are in KZT, for a specific city (Almaty), and come from real current offers. They are not converted foreign prices. |
| Structured specifications | Every product has a standardised specification table, with the same feature codes across sellers: capacity, area, inverter, energy class, noise, refrigerant and others. These are exactly the features needed for price prediction. |
| Popularity signals | Ratings, review counts and seller counts are available. |
| Accessibility | Catalog and product pages can be read without login. The paths used are not disallowed by `robots.txt`. |

**Alternatives considered:** Technodom.kz, Sulpak.kz and Mechta.kz are single retailers with smaller assortments (one seller, own pricing). Manufacturer websites usually show no Kazakhstani prices. Kaspi aggregates many sellers, so its catalog price (the lowest current offer) reflects the market better.

**Why Almaty:** it is the largest city and the default city of the task. Prices and availability on Kaspi depend on the city, so restricting the data to one city keeps prices comparable.
""")

md("""
## 5. Website structure analysis

The analysis was done step by step, without assuming any selector or endpoint in advance. The responses captured during the analysis are saved in `data/raw/samples/` so that this section can be reproduced offline.

### 5.1 robots.txt
""")

code("""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src import config, parser, scraper, validation

pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 80)
SAMPLES_DIR = PROJECT_ROOT / "data" / "raw" / "samples"
print("Project root:", PROJECT_ROOT.name)
""")

code("""
# robots.txt saved during the analysis (2026-11-30)
print((SAMPLES_DIR / "robots.txt").read_text(encoding="utf-8"))
""")

md("""
**Findings from robots.txt**

* The paths used by this project (`/shop/almaty/c/...`, `/shop/p/...`, `/yml/...`) are **not disallowed**. Only `/search/`, the cart, checkout, account, bank and admin areas are.
* `Crawl-delay: 10` asks for at most one request every 10 seconds. The scraper enforces this as a hard minimum.
* `Visit-time: 0400-0845` is a non-standard directive. Its original proposal defines the times in UTC, i.e. 09:00–13:45 Almaty time. By default the scraper waits for this window, and the option `--ignore-visit-time` disables the wait. **For this dataset, the product collection did not follow Visit-time**, so that it could finish in one session. Seller counts for the first 1,000 products were collected inside the window. Those for the remaining 827 were collected right after the second product run, outside the window, by project decision. The 10-second Crawl-delay was always kept. The setting is recorded in the collection report.

### 5.2 Catalog page: is the product list in the HTML?

The first attempt, a plain `requests.get(catalog_url)` with the default `python-requests` User-Agent, **timed out after 30 s**. The original stub notebook of this project recorded that error. The same request with an ordinary browser User-Agent returned HTTP 200 and about 350 KB of HTML.

That HTML, however, contains **no product cards**. The catalog is configured by a JavaScript object `BACKEND.components.catalog`, whose `productListData` is `undefined`. The product grid is rendered later by JavaScript.

### 5.3 Where the product list really comes from

To see where the browser gets the products, the page was opened once with **Playwright** (headless Chromium), and the requests it made were logged. Among them, one request returned the product list as JSON:

```
GET https://kaspi.kz/yml/product-view/pl/filters?q=:category:air conditioners:availableInZones:Magnum_ZONE1&page=0&...&c=750000000
Headers: Accept: application/json, text/*   X-KS-City: 750000000
```

The captured response is shown below.
""")

code("""
listing_sample = json.loads((SAMPLES_DIR / "listing_response_page0.json").read_text(encoding="utf-8"))
listing_data = listing_sample["response"]["data"]
print("Request:", listing_sample["request_url"])
print("Top-level keys of data:", list(listing_data)[:12], "...")
print("Products in category (Almaty):", listing_data["total"], "| cards on this page:", len(listing_data["cards"]))

example_card = {k: v for k, v in listing_data["cards"][0].items()
                if k in ("id", "title", "brand", "unitPrice", "unitSalePrice", "rating", "reviewsQuantity", "shopLink")}
example_card
""")

md("""
The response also contains the **filter panel**, so the scope of the project can be applied on the server side. The relevant filters are *Тип* (type) and *Способ установки* (installation method):
""")

code("""
relevant_filters = {"Air conditioners*Type", "Air conditioners*Installation method"}
rows = [
    {"filter": f["title"], "value": r["title"], "products": r["count"], "filter_code": r["id"]}
    for f in listing_data["filters"] if f["id"] in relevant_filters for r in f["rows"]
]
pd.DataFrame(rows)
""")

md("""
**Pagination.** The `pl/filters` endpoint serves only pages 0 and 1; page 2 returns **HTTP 400**. The first full run discovered this. Clicking page 3 in Playwright showed what the browser does for later pages: it calls a second endpoint, `GET /yml/product-view/pl/results?page=N&...&requestId=<id>`. The `requestId` is the `externalSearchQueryInfo.queryID` returned with page 0, and the response is a plain list of 12 cards. The scraper reproduces this: page 0 comes from `pl/filters` (total count and request id), and pages 1, 2, … come from `pl/results`.

Combining `Тип = сплит-система` and `Способ установки = настенный` removes mobile units, separate indoor and outdoor units, multi-split systems, and cassette, duct and floor units. With both filters, the Almaty catalog returned **1,798 products** on 2026-11-30 (checked with one extra request).

### 5.4 Product page: specifications

Product pages are different: they are **server-rendered**. The HTML returned by a plain `requests.get` already contains a `<script>` with `BACKEND.components.item = {...}`. That is a complete JSON object with the product card and the whole specification table, so no browser is needed for this part.
""")

code("""
product_html = (SAMPLES_DIR / "product_page_136601255.html").read_text(encoding="utf-8")
product_json = parser.extract_product_json(product_html)
print("Keys of the embedded object:", list(product_json))
print("Card:", {k: product_json["card"][k] for k in ("id", "title", "price", "rating", "reviewsQuantity")})

spec_rows = [
    {"group": group["name"], "feature_code": f["code"], "name": f["name"],
     "display_value": "; ".join(str(v["value"]) for v in f["featureValues"]),
     "machine_value": f["featureValues"][0]["originalValue"] if f["featureValues"] else None}
    for group in product_json["specifications"] for f in group["features"]
]
pd.DataFrame(spec_rows)
""")

md("""
Each feature has a stable **code** (e.g. `air conditioners*cooling capacity`), a human-readable display value (`12000 BTU/ч`) and a machine value (`12000`). The code is used for mapping because it does not depend on wording or language.

### 5.5 Number of sellers

The seller list on the product page is loaded by `POST /yml/offer-view/offers/<id>`. Its JSON response contains `offersCount`. A minimal request body (city, zone, product id) was verified to work with `requests`. This costs one additional request per product.

### 5.6 Summary and choice of method

| Data | Delivered as | Method chosen |
|---|---|---|
| Product list | JSON from `/yml/product-view/pl/filters` (page 0) and `/pl/results` (pages 1+), loaded by JS | `requests` → JSON |
| Specifications | JSON embedded in server-side HTML | `requests` → `BeautifulSoup` → `json` |
| Sellers count | JSON from `/yml/offer-view/offers/<id>` | `requests` → JSON |

**Chosen method: `requests` + `BeautifulSoup` + `json`, without a browser.** This is the simplest method that works. The scraper reads exactly the data the website delivers to every visitor's browser, so a headless browser is unnecessary: it would be about 10× slower, heavier and more fragile. Playwright was used only as a *diagnostic* tool, to find out where the data comes from.
""")

md("""
## 6. Library selection and justification

| Library | Role | Why |
|---|---|---|
| `requests` | HTTP client | Simple, standard and sufficient: all needed data is available over plain HTTP. A `Session` keeps connections and headers. |
| `beautifulsoup4` | HTML parsing | Locates the `<script>` tag that contains the product JSON. This is more robust than a regex over 350 KB of HTML. |
| `json` (stdlib) | JSON parsing | `JSONDecoder.raw_decode` reads exactly one JSON object from the script text and ignores the JavaScript that follows it. |
| `pandas` | Tabular data | Builds the DataFrame, exports CSV and computes validation statistics. |
| `pathlib` | Paths | OS-independent file paths relative to the project root. |
| `datetime` | Timestamps | `scraped_at` in UTC (ISO 8601), the Visit-time window and run durations. |
| `logging` | Monitoring | Progress, warnings and errors go to the console and to `logs/scraper.log`. |
| `playwright` | Analysis only | Used once to observe the catalog page's network requests. It is not used by the scraper. |
| `pytest` | Testing | Unit tests for the parsing and validation functions. |

Not used: **Selenium/Scrapy**. Selenium has the same disadvantages as Playwright for this task. Scrapy is a large framework, unnecessary for a single site with a hard 10-second rate limit.
""")

md("""
## 7. Data collection methodology

```
             ┌───────────────────────────── listing stage ─────────────────────────────┐
catalog API ─►  page 0, 1, 2, ...  ─► parse cards ─► de-duplicate by id ─► listing_cards.json (snapshot)
             └─────────────────────────────────────────────────────────────────────────┘
             ┌───────────────────────────── detail stage ──────────────────────────────┐
for each card not yet in checkpoint:
    product page ─► embedded JSON ─► map specifications ─► scope check ─► append to checkpoint_products.jsonl
             └─────────────────────────────────────────────────────────────────────────┘
sellers pass (separate, Visit-time window):  offers API ─► sellers_counts.jsonl
export:  checkpoint (+ sellers) ─► DataFrame ─► validation ─► CSV + collection_report.json
```

Key decisions:

1. **Server-side filtering first.** Kaspi's own filters select wall-mounted split systems. A second check in the code (`parser.get_exclusion_reason`) excludes items whose specifications contradict the scope, whose name contains words such as *внутренний блок*, *наружный блок*, *мобильный* or *промышлен…*, or whose refrigerant is R 404A (used only by commercial cold-room refrigeration units).
2. **Listing snapshot before details.** The order of the catalog can change during a run that lasts several hours. If listing pages and product pages were interleaved, products could be skipped or seen twice. The listing is therefore collected first and saved, and details are fetched from this fixed snapshot.
3. **Politeness.** One request every 10 seconds at most (robots.txt), a realistic User-Agent, and no parallel requests.
4. **Robustness.** Timeouts, connection errors and HTTP 429/5xx responses are retried up to 3 times with an increasing pause (30 s, 60 s). Other errors are logged and skipped.
5. **No data loss.** Each product is appended to a JSONL checkpoint as soon as it is processed. If a run is interrupted, re-running the same command resumes it.
6. **No fabrication.** A value missing on the page becomes `None` (an empty CSV cell). If a product page cannot be loaded, only the listing values are kept, and the row is flagged in the checkpoint (`detail_ok = false`).
7. **Pilot before full run.** A pilot of 15 products is collected into separate files and checked (Section 10) before the full run.
8. **Seller counts separately.** `sellers_count` doubles the number of requests, so it is collected by a separate `--sellers-only` pass. By default this pass **respects the robots.txt Visit-time window** (04:00–08:45 UTC = 09:00–13:45 Almaty): it waits for the window before starting and pauses if the window closes. About 1,000 requests at 10 s take roughly 2.8 hours, which fits in one window. The pass reuses the same checkpoint, and the CSV is re-exported with the merged values.

The collection parameters are centralised in `src/config.py`:
""")

code("""
{name: getattr(config, name) for name in (
    "CATALOG_PAGE_URL", "LISTING_API_URL", "LISTING_FILTER_QUERY", "LISTING_SORT", "CITY_NAME", "CITY_ID",
    "CRAWL_DELAY_SECONDS", "VISIT_TIME_START_UTC", "VISIT_TIME_END_UTC", "REQUEST_TIMEOUT_SECONDS",
    "MAX_RETRIES", "DEFAULT_MAX_PRODUCTS", "PILOT_MAX_PRODUCTS", "EXCLUDED_NAME_KEYWORDS")}
""")

md("""
## 8. Dataset schema

One row equals one unique product (`product_id`). There are 33 columns in four groups. A full description with Kaspi source codes is in `reports/data_dictionary.md`.
""")

code("""
groups = ([("product", c) for c in config.PRODUCT_COLUMNS] + [("specification", c) for c in config.SPECIFICATION_COLUMNS]
          + [("metadata", c) for c in config.METADATA_COLUMNS] + [("raw", c) for c in config.RAW_COLUMNS])
schema = pd.DataFrame(groups, columns=["group", "column"])
schema["kaspi_feature_codes"] = schema["column"].map(lambda c: ", ".join(parser.SPEC_FEATURE_CODES.get(c, [])))
schema.loc[schema["column"] == "heating_supported", "kaspi_feature_codes"] = "derived from: air conditioners*basic modes"
schema.loc[schema["column"].isin(["min_operating_temp_c", "max_operating_temp_c"]), "kaspi_feature_codes"] = \\
    ", ".join(parser.SPEC_FEATURE_CODES["operating_temperature"])
schema.loc[schema["column"] == "warranty_months", "kaspi_feature_codes"] = ", ".join(parser.SPEC_FEATURE_CODES["warranty"])
print("Number of columns:", len(schema))
schema
""")

md("""
## 9. Scraper implementation explanation

The code is split into three modules with separate responsibilities:

* **`src/parser.py`**: pure functions with no network access. They receive JSON/HTML and return Python objects, so they can be unit-tested with small fixtures.
* **`src/scraper.py`**: everything that touches the network or the file system: `PoliteClient`, the listing and detail stages, checkpoints, export and the command line interface.
* **`src/validation.py`**: data quality summary and checks.

### 9.1 Polite HTTP client

`PoliteClient.request` is the only place where HTTP requests are sent. Before every attempt it waits until 10 s have passed since the previous request, and it also waits for the Visit-time window if that check is enabled. It retries temporary failures with an increasing pause.
""")

code("""
import inspect
print(inspect.getsource(scraper.PoliteClient.request))
""")

md("""
### 9.2 Extracting the embedded product JSON

BeautifulSoup finds the `<script>` tag whose text contains `BACKEND.components.item`. The JSON object starts at the first `{` after the marker. `json.JSONDecoder().raw_decode` parses exactly one JSON value and reports where it ends, so the JavaScript after the object does not break the parsing.
""")

code("""
print(inspect.getsource(parser.extract_product_json))
""")

md("""
### 9.3 Mapping specifications to columns

`flatten_specifications` turns the nested groups into a dictionary `{feature_code: {name, value, original}}`. `map_specifications` then fills each English column from the first matching feature code in `SPEC_FEATURE_CODES`:

* numeric columns use the machine value (`12000`), falling back to the number in the display text (`"12000 BTU/ч"`);
* boolean columns accept `True/False` as well as `"true"/"false"` and `"да"/"нет"`;
* `heating_supported` is `True` when the basic modes contain *обогрев* (heating);
* the temperature range `"от −10 до 42"` is split into a minimum and a maximum. The parser handles the Unicode minus sign, dash ranges (`"16-32"` is 16…32, not 16 and −32), HTML entities (`&#43;` is `+`), values that list both units (the outdoor unit's range is used), and bounds given in any order or per mode (`"макс. 46, мин. -10"`, `"охлаждение: до 43; обогрев: от -7 до 24"`): the lowest number is the minimum and the highest is the maximum. A single `"до 43"` is an upper bound.

If no feature matches, the column stays `None`. Below, the full pipeline runs on the saved real product page (no network):
""")

code("""
matching_cards = [c for c in listing_data["cards"] if c["id"] == "136601255"]
sample_card = parser.parse_listing_response({"data": {"cards": matching_cards}})[0][0]
sample_record = parser.build_product_record(sample_card, product_json, sellers_count=None, scraped_at="(sample)")
print("Exclusion reason:", parser.get_exclusion_reason(sample_record))
pd.Series(sample_record).to_frame("value")
""")

md("""
Two details in this real example:

* `model` is derived from the name (`Midea AFI-12N8D1 Full DC Inverter + Wi-Fi белый` becomes `AFI-12N8D1 Full DC Inverter + Wi-Fi`), because Kaspi has no separate model field.
* The feature "Температура для эксплуатации…" says "от −10 до 165", which is clearly a seller's input error. The pilot showed that this feature is often wrong, so the temperature columns are taken from "Диапазон поддерживаемых температур" (−10…42) instead. Both original texts remain in `raw_specifications`. Apart from choosing the more reliable source, values are stored **as published**. Correcting them belongs to preprocessing (Week 13).

### 9.4 Unit tests

The parsing and validation functions are covered by unit tests (`tests/`). They check value parsing, listing parsing, JSON extraction, field mapping, missing values, scope exclusion, validation counts, checkpoint/seller merging and CSV export.
""")

code("""
import subprocess
result = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", str(PROJECT_ROOT / "tests")],
                        cwd=PROJECT_ROOT, capture_output=True, text=True)
print(result.stdout[-1500:])
""")

md("""
## 10. Data collection execution

The collection takes hours because of the 10-second delay, so it is run from the terminal (see `README.md`):

```bash
python -m src.scraper --pilot                          # 1. pilot: 15 products
python -m src.scraper                                # 2. full collection (whole catalog)
python -m src.scraper --sellers-only                  # 3. seller counts, inside the Visit-time window
```

The same functions can be called from the notebook. To prevent accidental multi-hour runs, the cells below only send requests when the flags are set to `True`.
""")

code("""
RUN_PILOT = False        # set to True to run the 15-product pilot from the notebook (~3 minutes)
RUN_FULL = False         # set to True to run the full collection (~5.5 hours for the whole catalog)
IGNORE_VISIT_TIME = False

if RUN_PILOT:
    scraper.setup_logging()
    scraper.run(config.PILOT_MAX_PRODUCTS, config.PILOT_CSV_PATH,
                config.DATA_RAW_DIR / "checkpoint_pilot.jsonl", config.DATA_RAW_DIR / "listing_cards_pilot.json",
                config.REPORTS_DIR / "pilot_report.json", collect_sellers=False,
                respect_visit_time=not IGNORE_VISIT_TIME, delay_seconds=config.CRAWL_DELAY_SECONDS,
                sellers_path=config.DATA_RAW_DIR / "sellers_counts_pilot.jsonl")
if RUN_FULL:
    scraper.setup_logging()
    scraper.run(config.DEFAULT_MAX_PRODUCTS, config.RAW_CSV_PATH, config.CHECKPOINT_PATH,
                config.LISTING_CACHE_PATH, config.COLLECTION_REPORT_PATH, collect_sellers=False,
                respect_visit_time=not IGNORE_VISIT_TIME, delay_seconds=config.CRAWL_DELAY_SECONDS,
                sellers_path=config.SELLERS_COUNTS_PATH)
print("Pilot CSV exists:", config.PILOT_CSV_PATH.exists(), "| Full CSV exists:", config.RAW_CSV_PATH.exists())
""")

md("""
### 10.1 Pilot validation

The pilot dataset must pass every structural check before the full run starts: unique IDs, names present, positive prices, URLs that match IDs, nulls instead of placeholder strings, only wall-mounted split systems, and the expected column order. Correspondence between specifications and products is also checked by hand for a few rows, by comparing them with the product pages opened through `product_url`.
""")

code("""
def load_dataset(path):
    return pd.read_csv(path, encoding="utf-8", dtype={"product_id": str})

if config.PILOT_CSV_PATH.exists():
    pilot = load_dataset(config.PILOT_CSV_PATH)
    print(f"Pilot: {len(pilot)} rows x {pilot.shape[1]} columns")
    display(pd.Series(validation.pilot_checks(pilot), name="passed").to_frame())
    display(pilot[["product_id", "name", "brand", "model", "price_kzt", "cooling_capacity_btu",
                   "room_area_m2", "inverter", "energy_efficiency_class", "product_url"]])
else:
    print("Pilot dataset not collected yet — run `python -m src.scraper --pilot`.")
""")

md("""
## 11. Basic data quality validation

The summary below is computed from the final CSV. It covers total and unique products, duplicates, the number of columns, missing values by column, the number of collected prices and the collection period.
""")

code("""
if config.RAW_CSV_PATH.exists():
    dataset = load_dataset(config.RAW_CSV_PATH)
    summary = validation.basic_validation(dataset)
    print(json.dumps({k: v for k, v in summary.items() if k != "missing_values_by_column"}, indent=2))
    display(pd.Series(validation.pilot_checks(dataset), name="passed").to_frame())
    missing = pd.DataFrame({"missing": summary["missing_values_by_column"]})
    missing["missing_%"] = (missing["missing"] / len(dataset) * 100).round(1)
    display(missing)
else:
    dataset = None
    print("Full dataset not collected yet — run `python -m src.scraper --max-products 1000`.")
""")

code("""
# Collection statistics written by the scraper (requests, duration, exclusions, runs)
if config.COLLECTION_REPORT_PATH.exists():
    report = json.loads(config.COLLECTION_REPORT_PATH.read_text(encoding="utf-8"))
    print(json.dumps({k: report[k] for k in ("parameters", "checkpoint", "runs") if k in report},
                     indent=2, ensure_ascii=False))
else:
    print("reports/collection_report.json does not exist yet.")
""")

md("""
## 12. CSV export

`scraper.export_csv` writes the DataFrame with `to_csv(index=False, encoding="utf-8")`:

* English column names in the fixed order of `config.ALL_COLUMNS`;
* one product per row; uniqueness of `product_id` is checked;
* missing values are empty cells, never `"None"` or `"nan"` strings;
* raw values are preserved: Russian category values, published numbers and the original specifications in `raw_specifications` as JSON;
* no cleaning, imputation or encoding (that is Week 13).
""")

code("""
if dataset is not None:
    print("File:", config.RAW_CSV_PATH.relative_to(PROJECT_ROOT),
          f"| {config.RAW_CSV_PATH.stat().st_size / 1024:.0f} KB | {dataset.shape[0]} rows x {dataset.shape[1]} columns")
    display(dataset.head(10))
""")

md("""
## 13. Problems and limitations

**Problems met during the collection**

1. **Plain requests timed out.** Kaspi did not answer requests with the default `python-requests` User-Agent. A normal browser User-Agent and `Accept-Language` header solved this.
2. **The product list is not in the HTML.** It is loaded by JavaScript. Observing the page's network traffic once with Playwright revealed the JSON endpoint, which was then used directly with `requests`.
3. **Rate limit.** `Crawl-delay: 10` allows at most 360 requests per hour. The whole catalog takes about 5.5 hours, plus about 5 more hours for the seller counts. Hence the resumable checkpoint, the separate sellers pass, and a collection split over two days.
4. **Inconsistent seller data.** Specifications are filled in by Kaspi or by sellers. Some features are missing, and some values are obviously wrong (e.g. a 165 °C operating temperature).
5. **Pagination limit.** The first full run stopped after 24 products, because the listing endpoint used for page 0 answers HTTP 400 from page 2 on. The run was stopped, the browser's own pagination requests were observed with Playwright, and the scraper was switched to the `pl/results` endpoint with `requestId` for later pages. The checkpoint let the collection resume without repeating finished work.
6. **Bugs found by the pilot.** The first pilot passed all structural checks, but a manual review of its 15 rows found three parsing problems. HTML entities such as `&#43;` were read as the number 43. A range `"16-32"` was read as 16 and −32. The `model` still contained "белый + монтажный комплект". All three were fixed and covered by new unit tests, and the pilot was collected again before the full run. This shows why the task requires checking a small pilot before the full collection.
7. **Problems found in the full data.** All 10 structural checks passed on the 1,000 collected products, but a manual review found two more issues. (a) 4 Intercold units passed Kaspi's split-system filter although they are refrigeration units for cold rooms (R 404A, −5…+5 °C). They are out of scope as industrial equipment. (b) 9 rows had min > max temperature, because sellers wrote the bounds in reverse order ("макс. 46°C, мин. -10°C"). Both rules were fixed and tested. The checkpoint keeps the full raw specifications, so the fixed rules were re-applied to the saved records without downloading the pages again. 4 more products from the saved listing replaced the excluded units.
8. **Late start of the seller-count pass.** The pass was planned for 09:00 Almaty, when the Visit-time window opens, but started at 09:45. It had waited with one long `time.sleep`, and on macOS that timer stops counting while the computer sleeps, so the night's sleep pushed the start later. All waits now use `sleep_until()`, which checks the real clock every 60 s. The pass then ran from 09:45 to 12:32, inside the window, and collected seller counts for all 1,000 products with no failed requests.
9. **Extension to the whole catalog.** The first dataset had the 1,000 most relevant products. It was then extended to the whole catalog, which had grown to 1,834 products by 2026-12-03. Thanks to the checkpoint, only the 832 missing product pages were downloaded. Two problems came up. (a) The listing stage stopped when the number of saved cards reached the catalog total, which would end too early if old saved cards had left the catalog. It now stops after this run has walked through the whole catalog. (b) The seller-count pass cut the export to its default of 1,000 rows. It now exports every in-scope product. A short network outage (DNS error) during the listing was handled by the retries. 5 more refrigeration units were excluded, and the final dataset has 1,827 products.

**Limitations of the dataset**
""")

code("""
for number, limitation in enumerate(validation.KNOWN_LIMITATIONS, start=1):
    print(f"{number}. {limitation}")
""")

md("""
## 14. Conclusion

* **Source:** Kaspi.kz, the largest marketplace in Kazakhstan, restricted to wall-mounted split systems in Almaty using Kaspi's own catalog filters.
* **Method:** after analysing the website, a browser-free scraper was built with `requests`, `BeautifulSoup` and `json`. It reads the catalog JSON endpoint and the JSON embedded in product pages, the same data the website sends to every browser.
* **Responsible collection:** robots.txt is followed (allowed paths only, at least 10 s between requests), with retries, logging, de-duplication and resumable checkpoints. No value is invented; unavailable information is stored as null.
* **Quality assurance:** a pilot run is validated before the full collection; unit tests cover parsing and validation; a data dictionary and a machine-readable collection report document the result.

The actual figures (number of products, completeness by column, collection period) are computed in Section 11 from the CSV and recorded in `reports/collection_report.json`. The raw dataset is ready for exploratory visualisation in Week 12 and for preprocessing in Week 13.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}
out_path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out_path)
print("written", out_path, len(cells), "cells")
