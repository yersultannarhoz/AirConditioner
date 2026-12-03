"""Collection logic for wall-mounted split-system air conditioners on Kaspi.kz.

Pipeline
--------
1. Listing stage: page through the catalog JSON endpoint (the same endpoint
   the catalog page calls in the browser) and store a snapshot of product
   cards in ``listing_cards.json``.
2. Detail stage: for every card, download the product page (server-rendered
   HTML with an embedded JSON object holding the specifications) and,
   optionally, the offers endpoint to count sellers.
3. Every processed product is appended to a JSONL checkpoint, so an
   interrupted run can be resumed without repeating requests.
4. The checkpoint is exported to CSV and a collection report is written.

Run ``python -m src.scraper --help`` for the command line options.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src import config, parser, validation

logger = logging.getLogger("kaspi_scraper")


def setup_logging(log_file: Path = config.LOG_FILE_PATH, level: int = logging.INFO) -> None:
    """Log to the console and to ``logs/scraper.log``."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    logger.setLevel(level)
    logger.handlers.clear()
    for handler in (logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


# ---------------------------------------------------------------------------
# HTTP client with rate limiting, visit-time window and retries
# ---------------------------------------------------------------------------
def seconds_until_visit_window(now_utc: datetime) -> float:
    """Return 0 if ``now_utc`` is inside the robots.txt Visit-time window,
    otherwise the number of seconds until the window opens."""
    start = now_utc.replace(hour=config.VISIT_TIME_START_UTC[0], minute=config.VISIT_TIME_START_UTC[1],
                            second=0, microsecond=0)
    end = now_utc.replace(hour=config.VISIT_TIME_END_UTC[0], minute=config.VISIT_TIME_END_UTC[1],
                          second=0, microsecond=0)
    if start <= now_utc < end:
        return 0.0
    if now_utc >= end:
        start += timedelta(days=1)
    return (start - now_utc).total_seconds()


def sleep_until(target_utc: datetime, step_seconds: float = 60.0) -> None:
    """Sleep until a wall-clock time, in short steps.

    A single long ``time.sleep`` does not count the time a Mac spends in
    system sleep, so it would wake up late. Re-checking the clock every
    ``step_seconds`` keeps the wake-up on time after the computer sleeps.
    """
    while True:
        remaining = (target_utc - datetime.now(timezone.utc)).total_seconds()
        if remaining <= 0:
            return
        time.sleep(min(step_seconds, remaining))


class PoliteClient:
    """``requests.Session`` wrapper that enforces the site's request limits.

    * at most one request every ``delay_seconds`` (robots.txt Crawl-delay);
    * optionally only inside the robots.txt Visit-time window;
    * retries timeouts, connection errors and 429/5xx responses with backoff.
    """

    def __init__(self, delay_seconds: float = config.CRAWL_DELAY_SECONDS,
                 respect_visit_time: bool = config.RESPECT_VISIT_TIME) -> None:
        self.session = requests.Session()
        self.session.headers.update(config.DEFAULT_HEADERS)
        self.delay_seconds = delay_seconds
        self.respect_visit_time = respect_visit_time
        self._last_request_time = 0.0
        self.request_count = 0
        self.failed_request_count = 0

    def _wait_before_request(self) -> None:
        if self.respect_visit_time:
            wait = seconds_until_visit_window(datetime.now(timezone.utc))
            if wait > 0:
                resume_at = datetime.now(timezone.utc) + timedelta(seconds=wait)
                logger.info("Outside robots.txt Visit-time window; sleeping until %s UTC",
                            resume_at.strftime("%Y-%m-%d %H:%M"))
                sleep_until(resume_at)
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < self.delay_seconds:
            time.sleep(self.delay_seconds - elapsed)

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response | None:
        """Send a request; return the response, or ``None`` after all retries failed."""
        kwargs.setdefault("timeout", config.REQUEST_TIMEOUT_SECONDS)
        for attempt in range(1, config.MAX_RETRIES + 1):
            self._wait_before_request()
            self._last_request_time = time.monotonic()
            self.request_count += 1
            try:
                response = self.session.request(method, url, **kwargs)
            except (requests.ConnectionError, requests.Timeout) as error:
                logger.warning("Attempt %d/%d failed for %s: %s", attempt, config.MAX_RETRIES, url, error)
            else:
                if response.status_code == 200:
                    return response
                if response.status_code not in config.RETRYABLE_STATUS_CODES:
                    logger.warning("HTTP %d for %s (not retried)", response.status_code, url)
                    self.failed_request_count += 1
                    return None
                logger.warning("HTTP %d on attempt %d/%d for %s",
                               response.status_code, attempt, config.MAX_RETRIES, url)
            if attempt < config.MAX_RETRIES:
                time.sleep(config.RETRY_BACKOFF_SECONDS * attempt)
        self.failed_request_count += 1
        logger.error("Giving up on %s", url)
        return None


# ---------------------------------------------------------------------------
# Listing stage
# ---------------------------------------------------------------------------
def fetch_listing_page(client: PoliteClient, page: int, request_id: str | None = None
                       ) -> dict[str, Any] | None:
    """Download one page of the filtered catalog as JSON.

    Page 0 comes from the ``pl/filters`` endpoint, which also returns the total
    count and a search ``requestId``. Later pages come from ``pl/results`` with
    that ``requestId``, exactly as the catalog page does in the browser.
    """
    if page == 0 or request_id is None:
        url = config.LISTING_API_URL
        params = {"q": config.LISTING_FILTER_QUERY, "sort": config.LISTING_SORT, "page": page,
                  "all": "false", "fl": "true", "ui": "d", "i": "-1", "c": config.CITY_ID}
    else:
        url = config.LISTING_RESULTS_API_URL
        params = {"page": page, "q": config.LISTING_FILTER_QUERY, "text": "",
                  "sort": config.LISTING_SORT, "qs": "", "requestId": request_id,
                  "ui": "d", "i": "-1", "c": config.CITY_ID}
    headers = {**config.JSON_API_HEADERS, "Referer": config.CATALOG_PAGE_URL}
    response = client.request("GET", url, params=params, headers=headers)
    if response is None:
        return None
    try:
        return response.json()
    except ValueError:
        logger.error("Listing page %d is not valid JSON", page)
        return None


def collect_listing_cards(client: PoliteClient, target_count: int, cache_path: Path) -> list[dict[str, Any]]:
    """Collect up to ``target_count`` unique product cards from the catalog.

    The result is saved to ``cache_path`` after every page; if the cache
    already holds enough cards, it is reused and no request is made.
    """
    cards: list[dict[str, Any]] = []
    if cache_path.exists():
        cards = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cards) >= target_count:
            logger.info("Using cached listing snapshot with %d cards (%s)", len(cards), cache_path.name)
            return cards[:target_count]
        logger.info("Cached listing has %d cards; collecting more", len(cards))

    seen_ids = {card["product_id"] for card in cards}
    page = 0
    total_reported: int | None = None
    request_id: str | None = None
    empty_pages = 0
    duplicates_in_listing = 0
    cards_seen_this_run = 0
    while len(cards) < target_count:
        payload = fetch_listing_page(client, page, request_id)
        if payload is None:
            logger.error("Stopping listing stage: page %d could not be downloaded", page)
            break
        page_cards, page_total = parser.parse_listing_response(payload)
        if page == 0:
            total_reported = page_total
            request_id = parser.parse_listing_request_id(payload)
        if not page_cards:
            empty_pages += 1
            if empty_pages >= 2:
                break
        cards_seen_this_run += len(page_cards)
        new_cards = [card for card in page_cards if card["product_id"] not in seen_ids]
        duplicates_in_listing += len(page_cards) - len(new_cards)
        for card in new_cards:
            seen_ids.add(card["product_id"])
            cards.append(card)
        cache_path.write_text(json.dumps(cards, ensure_ascii=False, indent=1), encoding="utf-8")
        logger.info("Listing page %d: %d cards (%d new), %d unique so far, catalog total=%s",
                    page, len(page_cards), len(new_cards), len(cards), total_reported)
        # Stop when this run has walked through the whole catalog. Counting the
        # cards seen in this run (not the cache size) matters when an older
        # cache holds products that have since left the catalog.
        if total_reported is not None and cards_seen_this_run >= total_reported:
            break
        page += 1
    if duplicates_in_listing:
        logger.info("Skipped %d repeated cards across listing pages", duplicates_in_listing)
    return cards[:target_count]


# ---------------------------------------------------------------------------
# Detail stage
# ---------------------------------------------------------------------------
def fetch_product_data(client: PoliteClient, card: dict[str, Any]) -> dict[str, Any] | None:
    """Download a product page and return its embedded product JSON."""
    url = parser.build_product_url(card.get("shop_link"), card["product_id"])
    response = client.request("GET", url)
    if response is None:
        return None
    product_data = parser.extract_product_json(response.text)
    if product_data is None:
        logger.warning("No embedded product JSON on %s", url)
    return product_data


def fetch_sellers_count(client: PoliteClient, product_id: str) -> int | None:
    """Ask the offers endpoint how many sellers offer the product in Almaty."""
    body = {
        "cityId": config.CITY_ID,
        "id": product_id,
        "merchantUID": [],
        "limit": 5,
        "page": 0,
        "sortOption": "PRICE",
        "zoneId": [config.DELIVERY_ZONE],
        "installationId": "-1",
    }
    headers = {**config.JSON_API_HEADERS, "Referer": f"{config.SHOP_URL}/p/-{product_id}/"}
    response = client.request("POST", config.OFFERS_API_URL.format(product_id=product_id),
                              json=body, headers=headers)
    if response is None:
        return None
    try:
        return parser.parse_sellers_count(response.json())
    except ValueError:
        return None


def load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    """Read already processed products (``{product_id: checkpoint_entry}``).

    Derived fields and the exclusion reason are recomputed with the current rules.
    """
    entries: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return entries
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                entry = json.loads(line)
                # Re-apply the current parsing and scope rules to the saved record, so a
                # rule fixed after collection does not require downloading the page again.
                entry["record"] = parser.refresh_derived_fields(entry["record"])
                entry["exclusion_reason"] = (entry["exclusion_reason"]
                                             or parser.get_exclusion_reason(entry["record"]))
                entries[entry["record"]["product_id"]] = entry
    return entries


def append_checkpoint(path: Path, record: dict[str, Any], exclusion_reason: str | None,
                      detail_ok: bool) -> None:
    """Append one processed product to the JSONL checkpoint (survives crashes)."""
    entry = {"record": record, "exclusion_reason": exclusion_reason, "detail_ok": detail_ok}
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def collect_products(max_products: int, checkpoint_path: Path, listing_cache_path: Path,
                     collect_sellers: bool = config.COLLECT_SELLERS_COUNT,
                     respect_visit_time: bool = config.RESPECT_VISIT_TIME,
                     delay_seconds: float = config.CRAWL_DELAY_SECONDS) -> dict[str, Any]:
    """Run the listing and detail stages and return run statistics.

    The function stops when ``max_products`` in-scope products are stored in
    the checkpoint or when the listing snapshot is exhausted.
    """
    client = PoliteClient(delay_seconds=delay_seconds, respect_visit_time=respect_visit_time)
    started_at = datetime.now(timezone.utc)
    # Small margin because a few cards may turn out to be out of scope.
    listing_target = math.ceil(max_products * 1.1) + 2
    cards = collect_listing_cards(client, listing_target, listing_cache_path)
    logger.info("Listing stage finished: %d candidate cards", len(cards))

    processed = load_checkpoint(checkpoint_path)
    in_scope_count = sum(1 for e in processed.values() if e["exclusion_reason"] is None)
    if processed:
        logger.info("Resuming: %d products already in checkpoint (%d in scope)",
                    len(processed), in_scope_count)

    for card in cards:
        if in_scope_count >= max_products:
            break
        if card["product_id"] in processed:
            continue
        product_data = fetch_product_data(client, card)
        sellers_count = fetch_sellers_count(client, card["product_id"]) if collect_sellers else None
        scraped_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record = parser.build_product_record(card, product_data, sellers_count, scraped_at)
        exclusion_reason = parser.get_exclusion_reason(record)
        append_checkpoint(checkpoint_path, record, exclusion_reason, detail_ok=product_data is not None)
        processed[record["product_id"]] = {"record": record, "exclusion_reason": exclusion_reason,
                                            "detail_ok": product_data is not None}
        if exclusion_reason:
            logger.info("Excluded %s (%s): %s", record["product_id"], record["name"], exclusion_reason)
            continue
        in_scope_count += 1
        logger.info("[%d/%d] %s | %s | %s KZT | sellers=%s", in_scope_count, max_products,
                    record["product_id"], record["name"], record["price_kzt"], sellers_count)

    finished_at = datetime.now(timezone.utc)
    return {
        "started_at_utc": started_at.isoformat(timespec="seconds"),
        "finished_at_utc": finished_at.isoformat(timespec="seconds"),
        "duration_minutes": round((finished_at - started_at).total_seconds() / 60, 1),
        "requests_sent_this_run": client.request_count,
        "failed_requests_this_run": client.failed_request_count,
        "listing_cards_available": len(cards),
    }


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def load_sellers_counts(path: Path) -> dict[str, int | None]:
    """Read seller counts collected by the separate ``--sellers-only`` pass."""
    counts: dict[str, int | None] = {}
    if not path.exists():
        return counts
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                entry = json.loads(line)
                counts[entry["product_id"]] = entry["sellers_count"]
    return counts


def collect_sellers_counts(checkpoint_path: Path, sellers_path: Path,
                           delay_seconds: float = config.CRAWL_DELAY_SECONDS,
                           respect_visit_time: bool = config.RESPECT_VISIT_TIME) -> dict[str, Any]:
    """Fill ``sellers_count`` for every in-scope product in the checkpoint.

    Results are appended to ``sellers_path`` one product at a time, so the pass
    can be interrupted and resumed. Products whose request failed (``null``)
    are retried on the next run. By default every request waits for the
    robots.txt Visit-time window (04:00-08:45 UTC); if the window closes
    mid-run, the pass pauses until the next day's window.
    """
    client = PoliteClient(delay_seconds=delay_seconds, respect_visit_time=respect_visit_time)
    if respect_visit_time:
        # Wait before reading the checkpoint, so products collected in the
        # meantime (e.g. by a main run that is still going) are included.
        wait = seconds_until_visit_window(datetime.now(timezone.utc))
        if wait > 0:
            logger.info("Sellers pass waits %.1f h for the robots.txt Visit-time window", wait / 3600)
            sleep_until(datetime.now(timezone.utc) + timedelta(seconds=wait))
    started_at = datetime.now(timezone.utc)
    entries = load_checkpoint(checkpoint_path)
    product_ids = [pid for pid, e in entries.items() if e["exclusion_reason"] is None]
    done = {pid for pid, count in load_sellers_counts(sellers_path).items() if count is not None}
    pending = [pid for pid in product_ids if pid not in done]
    logger.info("Sellers pass: %d products, %d already done, %d pending",
                len(product_ids), len(done), len(pending))
    for index, product_id in enumerate(pending, start=1):
        count = fetch_sellers_count(client, product_id)
        with sellers_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"product_id": product_id, "sellers_count": count,
                                   "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
                       + "\n")
        logger.info("Sellers [%d/%d] %s -> %s", index, len(pending), product_id, count)
    finished_at = datetime.now(timezone.utc)
    return {
        "started_at_utc": started_at.isoformat(timespec="seconds"),
        "finished_at_utc": finished_at.isoformat(timespec="seconds"),
        "duration_minutes": round((finished_at - started_at).total_seconds() / 60, 1),
        "requests_sent_this_run": client.request_count,
        "failed_requests_this_run": client.failed_request_count,
    }


def wait_until_almaty_time(start_time: str) -> None:
    """Sleep until the next occurrence of ``HH:MM`` in Almaty local time."""
    hour, minute = (int(part) for part in start_time.split(":"))
    almaty = timezone(timedelta(hours=config.ALMATY_UTC_OFFSET_HOURS))
    now = datetime.now(almaty)
    start = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if start <= now:
        start += timedelta(days=1)
    logger.info("Waiting until %s Almaty time to start", start.strftime("%Y-%m-%d %H:%M"))
    sleep_until(start.astimezone(timezone.utc))


def checkpoint_to_dataframe(checkpoint_path: Path, sellers_path: Path | None = None
                            ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the in-scope dataset from the checkpoint and count exclusions.

    Seller counts from ``sellers_path`` (if present) fill ``sellers_count``.
    """
    entries = load_checkpoint(checkpoint_path)
    sellers = load_sellers_counts(sellers_path) if sellers_path else {}
    rows = []
    for entry in entries.values():
        if entry["exclusion_reason"] is None:
            row = dict(entry["record"])
            if row.get("sellers_count") is None and sellers.get(row["product_id"]) is not None:
                row["sellers_count"] = sellers[row["product_id"]]
            rows.append(row)
    exclusions: dict[str, int] = {}
    for entry in entries.values():
        if entry["exclusion_reason"]:
            exclusions[entry["exclusion_reason"]] = exclusions.get(entry["exclusion_reason"], 0) + 1
    frame = pd.DataFrame(rows, columns=config.ALL_COLUMNS)
    failed_details = sum(1 for e in entries.values() if not e.get("detail_ok", True))
    stats = {"processed_products": len(entries), "excluded_products": sum(exclusions.values()),
             "products_without_detail_page": failed_details}
    return frame, {**stats, "exclusion_reasons": exclusions}


def export_csv(frame: pd.DataFrame, csv_path: Path) -> None:
    """Save the dataset as UTF-8 CSV (one product per row, nulls as empty cells)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False, encoding="utf-8")
    logger.info("Saved %d rows x %d columns to %s", len(frame), frame.shape[1], csv_path)


def run(max_products: int, csv_path: Path, checkpoint_path: Path, listing_cache_path: Path,
        report_path: Path | None, collect_sellers: bool, respect_visit_time: bool,
        delay_seconds: float, sellers_path: Path | None = None, sellers_only: bool = False
        ) -> pd.DataFrame:
    """Full pipeline: collect -> export CSV -> validate -> write report.

    With ``sellers_only=True`` only the seller-count pass runs; the CSV and
    report are then regenerated from the existing checkpoint.
    """
    if sellers_only:
        run_stats = {"mode": "sellers_only",
                     **collect_sellers_counts(checkpoint_path, sellers_path, delay_seconds,
                                              respect_visit_time)}
    else:
        run_stats = {"mode": "products",
                     **collect_products(max_products, checkpoint_path, listing_cache_path,
                                        collect_sellers, respect_visit_time, delay_seconds)}
    frame, checkpoint_stats = checkpoint_to_dataframe(checkpoint_path, sellers_path)
    if not sellers_only:
        # The sellers pass exports every in-scope product it has, whatever its --max-products.
        frame = frame.head(max_products)
    export_csv(frame, csv_path)

    summary = validation.basic_validation(frame)
    checks = validation.pilot_checks(frame)
    logger.info("Validation: %d rows, %d unique, %d duplicates, %d prices",
                summary["total_products"], summary["unique_products"],
                summary["duplicate_products"], summary["prices_collected"])
    for check_name, passed in checks.items():
        logger.info("Check %-40s %s", check_name, "PASS" if passed else "FAIL")

    if report_path is not None:
        report = {
            "source": {
                "website": "Kaspi.kz",
                "catalog_url": config.CATALOG_PAGE_URL,
                "listing_endpoint": config.LISTING_API_URL,
                "listing_filter": config.LISTING_FILTER_QUERY,
                "listing_sort": config.LISTING_SORT,
                "city": config.CITY_NAME,
                "currency": config.CURRENCY,
            },
            "parameters": {
                "max_products": max_products,
                "crawl_delay_seconds": delay_seconds,
                "respect_visit_time": respect_visit_time,
                "collect_sellers_count": collect_sellers,
            },
            "last_run": run_stats,
            "checkpoint": checkpoint_stats,
            "validation": summary,
            "checks": checks,
            "output_csv": str(csv_path.relative_to(config.PROJECT_ROOT)),
            "limitations": validation.KNOWN_LIMITATIONS,
        }
        previous_runs: list[dict[str, Any]] = []
        if report_path.exists():
            try:
                old_report = json.loads(report_path.read_text(encoding="utf-8"))
                previous_runs = old_report.get("runs", [])
            except ValueError:
                previous_runs = []
        report["runs"] = previous_runs + [run_stats]
        report["parameters"]["sellers_count_collected"] = int(frame["sellers_count"].notna().sum())
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                               encoding="utf-8")
        logger.info("Collection report written to %s", report_path)
    return frame


def parse_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(description="Collect Kaspi.kz air conditioner data.")
    argument_parser.add_argument("--pilot", action="store_true",
                                 help=f"pilot run with {config.PILOT_MAX_PRODUCTS} products and separate files")
    argument_parser.add_argument("--max-products", type=int, default=None,
                                 help=f"maximum in-scope products (default {config.DEFAULT_MAX_PRODUCTS})")
    argument_parser.add_argument("--with-sellers", action="store_true",
                                 help="also request the seller count for each product during collection")
    argument_parser.add_argument("--sellers-only", action="store_true",
                                 help="only fill sellers_count for products already collected")
    argument_parser.add_argument("--start-at", default=None, metavar="HH:MM",
                                 help="wait until this Almaty local time before starting")
    argument_parser.add_argument("--ignore-visit-time", action="store_true",
                                 help="do not wait for the robots.txt Visit-time window")
    argument_parser.add_argument("--delay", type=float, default=config.CRAWL_DELAY_SECONDS,
                                 help="seconds between requests (never below robots.txt Crawl-delay)")
    return argument_parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    setup_logging()
    delay = max(arguments.delay, config.CRAWL_DELAY_SECONDS)
    if arguments.pilot:
        max_products = arguments.max_products or config.PILOT_MAX_PRODUCTS
        csv_path = config.PILOT_CSV_PATH
        checkpoint_path = config.DATA_RAW_DIR / "checkpoint_pilot.jsonl"
        listing_cache_path = config.DATA_RAW_DIR / "listing_cards_pilot.json"
        report_path = config.REPORTS_DIR / "pilot_report.json"
        sellers_path = config.DATA_RAW_DIR / "sellers_counts_pilot.jsonl"
    else:
        max_products = arguments.max_products or config.DEFAULT_MAX_PRODUCTS
        csv_path = config.RAW_CSV_PATH
        checkpoint_path = config.CHECKPOINT_PATH
        listing_cache_path = config.LISTING_CACHE_PATH
        report_path = config.COLLECTION_REPORT_PATH
        sellers_path = config.SELLERS_COUNTS_PATH
    if arguments.start_at:
        wait_until_almaty_time(arguments.start_at)
    collect_sellers = arguments.with_sellers or config.COLLECT_SELLERS_COUNT
    logger.info("Starting %s %s: max_products=%d, delay=%.0fs, sellers=%s, visit_time=%s",
                "pilot" if arguments.pilot else "full",
                "sellers pass" if arguments.sellers_only else "collection", max_products, delay,
                collect_sellers, not arguments.ignore_visit_time)
    run(max_products, csv_path, checkpoint_path, listing_cache_path, report_path,
        collect_sellers=collect_sellers, respect_visit_time=not arguments.ignore_visit_time,
        delay_seconds=delay, sellers_path=sellers_path, sellers_only=arguments.sellers_only)


if __name__ == "__main__":
    main()
