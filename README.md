# Air Conditioner Market Analysis and Price Prediction in Kazakhstan

Academic project for *Python for Data Engineering*. The goal is to analyse the air conditioner market in Kazakhstan and predict prices from technical specifications.

| Week | Stage | Status |
|---|---|---|
| 11 | Data scraping | implemented |
| 12 | Matplotlib & Seaborn: exploratory data analysis | implemented |
| 13 | Data preprocessing | implemented |
| 14 | Scikit-learn | – |
| 15 | Final project | – |

## Data source

Kaspi.kz, category **Кондиционеры**, city **Almaty**: <https://kaspi.kz/shop/almaty/c/air%20conditioners/>.
Scope: residential **wall-mounted split systems** (Kaspi filters *Тип = сплит-система*, *Способ установки = настенный*). In Almaty, 1,798 products matched these filters on 2026-11-30.

**Collected dataset:** 1,827 unique products × 33 columns, the whole Almaty catalog for these filters. It covers 121 brands, every row is priced (14,999–1,999,990 KZT, median 229,000), and `sellers_count` is filled for every product (1–24, median 2). 1,836 product pages were processed: 9 were excluded as cold-room refrigeration units (R 404A), and none failed. Collection ran on two days: 1,000 products on 2026-11-30 (seller counts on 2026-12-01, inside the Visit-time window) and the remaining 827 on 2026-12-03 (seller counts the same night, outside the window). The 5 runs sent 3,910 requests in total, with no failed requests.

### How the data is collected

| What | Where | Format |
|---|---|---|
| Product cards (id, name, brand, price, rating, reviews) | `GET https://kaspi.kz/yml/product-view/pl/filters` for page 0 (total + `requestId`), then `GET .../pl/results?page=N&requestId=...` for later pages. These are the JSON endpoints the catalog page calls in the browser. | JSON |
| Technical specifications | Product page `https://kaspi.kz/shop/p/...-<id>/?c=750000000`, server-rendered with an embedded `BACKEND.components.item = {...}` object | HTML + embedded JSON |
| Number of sellers | `POST https://kaspi.kz/yml/offer-view/offers/<id>` (called by the product page) | JSON |

The scraper uses only `requests`, `BeautifulSoup` and `json`; it doesn't need a browser. Playwright was used once, during the website analysis, to see which requests the catalog page makes.

### Politeness rules (from `https://kaspi.kz/robots.txt`)

* `Crawl-delay: 10`: the scraper sends **at most one request every 10 s** and cannot go faster (`--delay` is never accepted below 10).
* The paths used (`/shop/almaty/c/`, `/shop/p/`, `/yml/`) are not disallowed.
* `Visit-time: 0400-0845` (UTC, non-standard): by default the scraper waits for this window. `--ignore-visit-time` disables the wait.

## Project structure

```
data/raw/air_conditioners_raw.csv    final dataset (created by the scraper)
data/raw/samples/                    real responses saved during the website analysis
notebooks/01_data_scraping.ipynb     Week 11: how the data was collected
notebooks/02_eda.ipynb               Week 12: exploratory data analysis (14 plots)
notebooks/03_preprocessing.ipynb     Week 13: outliers, missing values, categorical data, new features
notebooks/lecture13_exercises.ipynb  Week 13: Lecture 13 code, exercises 1-2, self-check answers
data/processed/                      clean table and numeric model table (created by notebook 03)
src/config.py                        all settings (URLs, filters, delays, columns)
src/scraper.py                       network, rate limiting, retries, checkpoints, CLI
src/parser.py                        pure parsing functions (no network)
src/validation.py                    data quality summary and checks
src/eda.py                           typed analysis view and helpers for the EDA
src/preprocessing.py                 Week 13 cleaning, imputation, encoding, features, data contract
tests/                               pytest unit tests for parsing and validation
tools/build_notebook.py              generates notebook 01 (then run it with nbconvert --execute)
tools/build_eda_notebook.py          generates notebook 02
tools/build_preprocessing_notebook.py  generates notebook 03
tools/build_lecture13_notebook.py    generates the Lecture 13 exercises notebook
reports/collection_report.json       statistics of the collection (created by the scraper)
reports/data_dictionary.md           description of every raw column
reports/data_dictionary_processed.md description of the processed files
reports/preprocessing_report.json    every preprocessing rule and the rows it changed
reports/figures/                     EDA figures 01-14 and preprocessing figures 15-19 as PNG
logs/scraper.log                     collection log
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# only needed to repeat the network analysis with Playwright:
playwright install chromium
```

## Usage

```bash
# 1. Unit tests
python -m pytest -q

# 2. Pilot: 15 products -> data/raw/air_conditioners_pilot.csv, reports/pilot_report.json
python -m src.scraper --pilot

# 3. Full collection: every product of the catalog (default limit 3000) -> data/raw/air_conditioners_raw.csv
python -m src.scraper

# 4. Seller counts in a separate pass inside the robots.txt Visit-time window
#    (waits for 04:00-08:45 UTC = 09:00-13:45 Almaty; fills sellers_count, re-exports the CSV)
python -m src.scraper --sellers-only
```

Useful options: `--ignore-visit-time` (don't wait for the robots.txt window), `--start-at HH:MM` (wait until an Almaty local time before starting), `--with-sellers` (request seller counts during collection, which doubles the time), `--delay N` (seconds between requests, minimum 10).

**Runtime.** Each request takes 10 s. The whole catalog (about 1,830 products plus about 155 listing pages) needs about 2,000 requests, roughly 5.5 hours. The sellers pass adds another ~5 hours, which is longer than one Visit-time window, so a pass that respects the window continues the next day. `--max-products N` collects fewer products.

**Interruptions.** Every product is appended to `data/raw/checkpoint_products.jsonl` as soon as it is parsed. The listing snapshot is saved to `data/raw/listing_cards.json`. Re-running the same command resumes where the previous run stopped. Delete these files to start from scratch.

## Exploratory data analysis (Week 12)

```bash
python tools/build_eda_notebook.py notebooks/02_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_eda.ipynb
```

`notebooks/02_eda.ipynb` has 14 plots of different types (bar, histogram + KDE, count, 100 % stacked bar, box, split violin, scatter, regression, ECDF, line with interval band, boxen, heatmap, pair plot). Each one is followed by its observations. The raw CSV is not changed; cleaning decisions are listed as recommendations for Week 13.

Main findings:
* Price is right-skewed (median 229 thousand KZT); log(price) is nearly symmetric.
* Size drives price: room area (Spearman 0.61) and capacity (0.52), which are strongly collinear (0.85).
* Inverter models cost 20–45 % more than non-inverter models of the same capacity; Wi-Fi models are also more expensive.
* 121 brands; the 10 largest cover about half of the products.
* EDA found 2 Polair cold-room units that passed the Week 11 filter, plus seller entry errors (units in kW, BTU in thousands) to fix in Week 13.

## Data preprocessing (Week 13)

```bash
python tools/build_preprocessing_notebook.py notebooks/03_preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_preprocessing.ipynb
python tools/build_lecture13_notebook.py notebooks/lecture13_exercises.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/lecture13_exercises.ipynb
```

`notebooks/03_preprocessing.ipynb` follows the order of Lecture 13 and covers the four parts of Task 8. Output: `data/processed/air_conditioners_clean.csv` (1,824 × 64, readable) and `data/processed/air_conditioners_model_ready.csv` (1,824 × 88, numeric, not scaled). Both pass a data contract before they are saved.

1. **Outliers.** IQR rule vs z-score on price and log(price); drop / cap / flag compared. The 6 log-price outliers are real premium units, so they are **flagged** (`price_outlier`), not removed. Technical outliers were mostly unit mistakes: 43 capacities (entered in thousands or in watts) and 40 power values (in kW) were rescaled; values that contradict physics (cooling power vs capacity, efficiency outside 2–6, setpoint ranges stored as operating temperatures) became NaN. 3 rows were dropped (2 cold-room units, 1 listing with contradictory specifications).
2. **Missing values.** Deletion: `dropna()` would keep 0 rows (19 % even on the technical columns only), and gaps depend on the brand, so only columns are dropped (1 empty, 3 constant). Zero fill: no heating mode → 0 W; unpublished yes/no features → 0 with an indicator. Mean: noise level. Median: rating (0 = "not rated" converted first). Group-wise median by capacity band or inverter: power consumption, heating power, temperatures, unit weight, pipe length. Defaults: the mode for energy class, `unknown` for country and refrigerant, room area × 343 BTU/m² for capacity, capacity × 0.293 for cooling power, inverter from the product name.
3. **Categorical data.** Energy class → ordinal rank; refrigerant (7 spellings → 4 groups), country, colour, capacity band and brand (22 brands with ≥ 20 products + Other) → one-hot; brand frequency as a number. `OneHotEncoder(handle_unknown="ignore")` and `StandardScaler` are fitted on the first collection day only to show leakage-free fitting.
4. **New features (16).** EER, BTU per m², operating temperature range, low-temperature heating, outdoor unit weight and pipe length parsed from `raw_specifications`, number of functions, installation-kit and gift bundles from the name, popularity transforms, brand frequency, collection day. Outdoor unit weight correlates with log(price) as strongly as capacity (Spearman 0.61).

See [`reports/data_dictionary_processed.md`](reports/data_dictionary_processed.md).

## Data documentation

See [`reports/data_dictionary.md`](reports/data_dictionary.md) and the notebook [`notebooks/01_data_scraping.ipynb`](notebooks/01_data_scraping.ipynb).
