"""One entry point for every stage of the final project.

    python pipeline.py run-all                   # scrape -> prepare -> train -> evaluate -> save
    python pipeline.py run-all --skip-scrape     # the same with the existing raw CSV
    python pipeline.py scrape                    # stage 1 only
    python pipeline.py train                     # stages 2-5 only (same as run-all --skip-scrape)
    python pipeline.py predict --file data/new_records.csv --out reports/predictions.csv
    python pipeline.py predict --record brand=Midea room_area_m2=35 inverter=true wifi=true
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src import config, predict, prepare, scraper, train

logger = logging.getLogger("pipeline")


def scrape(args: argparse.Namespace) -> None:
    """Stage 1: the Week 11 scraper. Resumes from its checkpoint; respects robots.txt."""
    scraper.run(
        max_products=args.max_products,
        csv_path=config.RAW_CSV_PATH,
        checkpoint_path=config.CHECKPOINT_PATH,
        listing_cache_path=config.LISTING_CACHE_PATH,
        report_path=config.COLLECTION_REPORT_PATH,
        collect_sellers=False,                      # not a model feature
        respect_visit_time=not args.ignore_visit_time,
        delay_seconds=config.CRAWL_DELAY_SECONDS,
        sellers_path=config.SELLERS_COUNTS_PATH,
    )


def train_and_report() -> None:
    metrics = train.run_training(config.RAW_CSV_PATH)
    test, base = metrics["test"], metrics["test_baseline_median"]
    print(f"\nFinal model: {metrics['chosen_model']} (chosen by {config.CV_FOLDS}-fold cross-validation)")
    print(f"Test set ({metrics['rows']['test']} products): MAE {test['mae']:,.0f} KZT, "
          f"RMSE {test['rmse']:,.0f} KZT, R² {test['r2']:.3f}, MAPE {test['mape']:.1%}")
    print(f"Baseline (median price): MAE {base['mae']:,.0f} KZT, R² {base['r2']:.3f}")
    print(f"Saved: {config.MODEL_PATH.relative_to(config.PROJECT_ROOT)}, "
          f"{config.METRICS_PATH.relative_to(config.PROJECT_ROOT)}, "
          f"{config.CV_RESULTS_PATH.relative_to(config.PROJECT_ROOT)}, "
          f"{config.NEW_RECORDS_PATH.relative_to(config.PROJECT_ROOT)}")


def run_predict(args: argparse.Namespace) -> None:
    if bool(args.file) == bool(args.record):
        raise ValueError("give either --file PATH or --record column=value ...")
    if args.file:
        result = predict.predict_file(Path(args.file), Path(args.out))
        print(result[["name", "brand", predict.PREDICTION_COLUMN]].to_string(index=False))
        print(f"\n{len(result)} predictions saved to {args.out}")
    else:
        result = predict.predict_frame(predict.parse_record(args.record))
        print(f"Predicted price: {result[predict.PREDICTION_COLUMN].iloc[0]:,.0f} KZT")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kaspi air conditioner price model: all stages.")
    commands = parser.add_subparsers(dest="command", required=True)

    run_all = commands.add_parser("run-all", help="scrape, prepare, train, evaluate and save the model")
    run_all.add_argument("--skip-scrape", action="store_true", help="use the existing raw CSV")
    for sub in (run_all, commands.add_parser("scrape", help="stage 1 only: collect data from Kaspi.kz")):
        sub.add_argument("--max-products", type=int, default=config.DEFAULT_MAX_PRODUCTS)
        sub.add_argument("--ignore-visit-time", action="store_true",
                         help="do not wait for the robots.txt Visit-time window (04:00-08:45 UTC)")
    commands.add_parser("train", help="stages 2-5 with the existing raw CSV")

    pred = commands.add_parser("predict", help="predict prices for a new file or one record")
    pred.add_argument("--file", help="CSV in the raw scraped format, without the price")
    pred.add_argument("--out", default=str(config.PREDICTIONS_PATH.relative_to(config.PROJECT_ROOT)))
    pred.add_argument("--record", nargs="+", metavar="COLUMN=VALUE", help="one record typed by hand")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    scraper.setup_logging()
    train_logger = logging.getLogger("src.train")
    train_logger.setLevel(logging.INFO)
    train_logger.handlers[:] = [logging.StreamHandler()]
    train_logger.handlers[0].setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
    try:
        if args.command in ("run-all", "scrape") and not getattr(args, "skip_scrape", False):
            scrape(args)
        if args.command in ("run-all", "train"):
            train_and_report()
        if args.command == "predict":
            run_predict(args)
    except (prepare.MissingColumnsError, FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
