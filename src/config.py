"""Central configuration for the Kaspi.kz air conditioner scraper.

All values that a user might want to change (paths, limits, delays, filters)
live here so that the collection logic itself stays free of magic numbers.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

RAW_CSV_PATH = DATA_RAW_DIR / "air_conditioners_raw.csv"
PILOT_CSV_PATH = DATA_RAW_DIR / "air_conditioners_pilot.csv"
# Week 13 preprocessing output (the raw CSV is never changed).
CLEAN_CSV_PATH = DATA_PROCESSED_DIR / "air_conditioners_clean.csv"
MODEL_READY_CSV_PATH = DATA_PROCESSED_DIR / "air_conditioners_model_ready.csv"
PREPROCESSING_REPORT_PATH = REPORTS_DIR / "preprocessing_report.json"
# Intermediate results: one JSON object per line, appended after every product.
CHECKPOINT_PATH = DATA_RAW_DIR / "checkpoint_products.jsonl"
LISTING_CACHE_PATH = DATA_RAW_DIR / "listing_cards.json"
# Seller counts are collected in a separate pass (inside the Visit-time window) and merged on export.
SELLERS_COUNTS_PATH = DATA_RAW_DIR / "sellers_counts.jsonl"
COLLECTION_REPORT_PATH = REPORTS_DIR / "collection_report.json"
LOG_FILE_PATH = LOGS_DIR / "scraper.log"

# ---------------------------------------------------------------------------
# Data source
# ---------------------------------------------------------------------------
BASE_URL = "https://kaspi.kz"
SHOP_URL = f"{BASE_URL}/shop"
CATALOG_PAGE_URL = f"{SHOP_URL}/almaty/c/air%20conditioners/"
# JSON endpoint that the catalog page itself calls from the browser to render
# the product grid (discovered by observing the page's network requests).
# Page 0 (with filters, total count and a search request id):
LISTING_API_URL = f"{BASE_URL}/yml/product-view/pl/filters"
# Pages 1, 2, ...: the "filters" endpoint answers HTTP 400 beyond page 1; the
# browser pages through this endpoint instead, passing the request id of page 0.
LISTING_RESULTS_API_URL = f"{BASE_URL}/yml/product-view/pl/results"
# JSON endpoint that the product page calls to show the list of sellers.
OFFERS_API_URL = f"{BASE_URL}/yml/offer-view/offers/{{product_id}}"

CITY_NAME = "Almaty"
CITY_ID = "750000000"          # Kaspi internal id of Almaty (used in ?c=...)
DELIVERY_ZONE = "Magnum_ZONE1"  # Almaty delivery zone used by the catalog
CURRENCY = "KZT"

# Server-side catalog filters: split systems + wall-mounted installation.
# Filter codes were copied from the catalog's own filter panel.
LISTING_FILTER_QUERY = (
    ":category:Air conditioners"
    f":availableInZones:{DELIVERY_ZONE}"
    ":Air conditioners*Type:сплит-система"
    ":Air conditioners*Installation method:настенный"
)
LISTING_SORT = "relevance"

# ---------------------------------------------------------------------------
# Politeness / request limits (from https://kaspi.kz/robots.txt)
# ---------------------------------------------------------------------------
# robots.txt declares "Crawl-delay: 10", i.e. at most one request every 10 s.
CRAWL_DELAY_SECONDS = 10.0
# robots.txt declares "Visit-time: 0400-0845". This is a non-standard directive;
# its original proposal defines the times in UTC.
VISIT_TIME_START_UTC = (4, 0)
VISIT_TIME_END_UTC = (8, 45)
RESPECT_VISIT_TIME = True

REQUEST_TIMEOUT_SECONDS = 30
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 30  # multiplied by the attempt number
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
DEFAULT_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
}
JSON_API_HEADERS = {
    "Accept": "application/json, text/*",
    "X-KS-City": CITY_ID,
}

# ---------------------------------------------------------------------------
# Collection size
# ---------------------------------------------------------------------------
DEFAULT_MAX_PRODUCTS = 3000  # upper limit of the task; Almaty has ~1,830 products, so the run takes all of them
PILOT_MAX_PRODUCTS = 15
COLLECT_SELLERS_COUNT = False  # collected later by the separate --sellers-only pass,
                               # inside the robots.txt Visit-time window
# Kaspi works in Almaty time (UTC+5); used for the optional --start-at option.
ALMATY_UTC_OFFSET_HOURS = 5

# ---------------------------------------------------------------------------
# Product scope (second line of defence after the server-side filters)
# ---------------------------------------------------------------------------
REQUIRED_CONDITIONER_TYPE = "сплит-система"
REQUIRED_INSTALLATION_TYPE = "настенный"
# Lower-case keywords in the product name that indicate an out-of-scope item.
EXCLUDED_NAME_KEYWORDS = (
    "внутренний блок",
    "наружный блок",
    "внешний блок",
    "мобильный",
    "промышлен",       # промышленный / полупромышленный
    "запчаст",
)
# Refrigerants used only by commercial refrigeration units (cold rooms), never by
# residential air conditioners. Such products appear under Kaspi's split-system filter.
EXCLUDED_REFRIGERANTS = ("R 404A",)

# ---------------------------------------------------------------------------
# Output schema (column order of the CSV)
# ---------------------------------------------------------------------------
PRODUCT_COLUMNS = [
    "product_id", "name", "brand", "model", "price_kzt", "rating",
    "reviews_count", "sellers_count", "product_url",
]
SPECIFICATION_COLUMNS = [
    "conditioner_type", "installation_type", "inverter", "cooling_capacity_btu",
    "room_area_m2", "cooling_power_w", "heating_power_w",
    "cooling_consumption_w", "heating_consumption_w", "energy_efficiency_class",
    "noise_level_db", "refrigerant", "wifi", "heating_supported",
    "dehumidification", "installation_kit", "min_operating_temp_c",
    "max_operating_temp_c", "warranty_months", "country_of_origin", "color",
]
METADATA_COLUMNS = ["city", "scraped_at"]
RAW_COLUMNS = ["raw_specifications"]
ALL_COLUMNS = PRODUCT_COLUMNS + SPECIFICATION_COLUMNS + METADATA_COLUMNS + RAW_COLUMNS

# ---------------------------------------------------------------------------
# Final project: price prediction model
# ---------------------------------------------------------------------------
TASK_TYPE = "regression"
TARGET = "price_kzt"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
# Records kept aside before training; saved without the price as new data for `predict`.
N_NEW_RECORDS = 20

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
NEW_RECORDS_PATH = PROJECT_ROOT / "data" / "new_records.csv"
NEW_RECORDS_ANSWERS_PATH = PROJECT_ROOT / "data" / "new_records_answers.csv"
METRICS_PATH = REPORTS_DIR / "metrics.json"
CV_RESULTS_PATH = REPORTS_DIR / "cv_results.csv"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.csv"
PREDICTIONS_PATH = REPORTS_DIR / "predictions.csv"

# Features made by src/prepare.py. Popularity columns (rating, reviews, sellers) are
# not used: a new listing does not have them yet, and they describe demand, not the product.
NUMERIC_FEATURES = [
    "room_area_m2", "cooling_capacity_btu", "eer", "energy_class_rank", "noise_level_db",
    "min_operating_temp_c", "outdoor_unit_weight_kg", "max_pipe_length_m", "n_extra_functions",
]
# 0/1 flags: imputed but neither capped nor scaled, so a coefficient = effect of having the flag.
BINARY_FEATURES = ["low_temp_heating", "kit_in_name", "gift_in_name"]
CATEGORICAL_FEATURES = [
    "brand", "inverter", "wifi", "heating_supported", "dehumidification",
    "refrigerant", "country_group", "color_group",
]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
# A new record must have at least these raw columns; every other column may be missing.
REQUIRED_COLUMNS = ["brand", "room_area_m2"]
# Brands with fewer training products than this share one "infrequent" column.
MIN_BRAND_PRODUCTS = 20
# Outlier capping: limits Q1 - k*IQR and Q3 + k*IQR are learned on the training set.
CAP_IQR_FACTOR = 3.0
