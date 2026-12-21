"""Stages 3-5 of the final project: split, cross-validation, test metrics, saving the model.

Order of the steps (nothing that learns from data sees the test set before the last step):

1. read the raw CSV, remove unusable rows (``prepare.clean_rows``);
2. set ``N_NEW_RECORDS`` products aside as "new data" (saved without the price);
3. ``prepare`` the rest, split into training (80 %) and test (20 %) sets;
4. compare the candidate models with 5-fold cross-validation on the training set;
5. choose the model with the lowest cross-validation MAE, fit it on the training set
   and evaluate it once on the test set;
6. refit the chosen model on all records (training + test) and save it.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import KFold, cross_validate, train_test_split

from src import config, model, prepare

logger = logging.getLogger(__name__)

CV_SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}


def load_raw(path: Path = config.RAW_CSV_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python pipeline.py scrape` first")
    return pd.read_csv(path, dtype={"product_id": "string"})


def set_aside_new_records(clean: pd.DataFrame, n: int = config.N_NEW_RECORDS,
                          random_state: int = config.RANDOM_STATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split off ``n`` random products that the model never sees (the "new file" for predict)."""
    new_records = clean.sample(n=n, random_state=random_state)
    return clean.drop(index=new_records.index).reset_index(drop=True), new_records.reset_index(drop=True)


def split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """80/20 split of the prepared table into X_train, X_test, y_train, y_test."""
    X, y = data[config.FEATURES], data[config.TARGET]
    return train_test_split(X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)


def cross_validate_models(models: dict, X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """5-fold cross-validation of every model on the training set: mean and std of each metric."""
    folds = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    rows = []
    for name, pipeline in models.items():
        scores = cross_validate(pipeline, X_train, y_train, cv=folds, scoring=CV_SCORING)
        row = {"model": name}
        for metric in CV_SCORING:
            values = scores[f"test_{metric}"] * (-1 if metric != "r2" else 1)
            row[f"{metric}_mean"], row[f"{metric}_std"] = values.mean(), values.std()
        rows.append(row)
        logger.info("CV %-20s MAE %9.0f ± %6.0f  R² %.3f ± %.3f", name, row["mae_mean"],
                    row["mae_std"], row["r2_mean"], row["r2_std"])
    return pd.DataFrame(rows)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
    }


def choose_model(cv_results: pd.DataFrame) -> str:
    """The final model is the one with the lowest mean cross-validation MAE."""
    return str(cv_results.sort_values("mae_mean").iloc[0]["model"])


def run_training(raw_path: Path = config.RAW_CSV_PATH) -> dict[str, Any]:
    """Run stages 3-5 and write models/model.joblib and the reports. Returns the metrics."""
    raw = load_raw(raw_path)
    clean, removed = prepare.clean_rows(raw)
    pool, new_records = set_aside_new_records(clean)
    data = prepare.prepare(pool)
    X_train, X_test, y_train, y_test = split(data)
    logger.info("Rows: raw %d, clean %d, new records %d, train %d, test %d",
                len(raw), len(clean), len(new_records), len(X_train), len(X_test))

    models = model.candidate_models()
    cv_results = cross_validate_models(models, X_train, y_train)
    best_name = choose_model(cv_results)
    logger.info("Chosen by cross-validation: %s", best_name)

    # The test set is used once: the chosen model and the baseline, fitted on the training set.
    final = models[best_name].fit(X_train, y_train)
    baseline = models["baseline_median"].fit(X_train, y_train)
    test_pred = final.predict(X_test)
    test_metrics = regression_metrics(y_test, test_pred)
    baseline_metrics = regression_metrics(y_test, baseline.predict(X_test))
    logger.info("Test %s: MAE %.0f, RMSE %.0f, R² %.3f, MAPE %.1f%% (baseline MAE %.0f)", best_name,
                test_metrics["mae"], test_metrics["rmse"], test_metrics["r2"],
                test_metrics["mape"] * 100, baseline_metrics["mae"])

    test_table = data.loc[X_test.index, ["product_id", "name", "brand", config.TARGET]].assign(
        predicted_price_kzt=test_pred.round(), error_kzt=(test_pred - y_test).round())

    # Refit on every record (training + test) for the saved model.
    final_all = model.candidate_models()[best_name].fit(data[config.FEATURES], data[config.TARGET])
    bundle = {
        "pipeline": final_all,
        "model_name": best_name,
        "task_type": config.TASK_TYPE,
        "target": config.TARGET,
        "features": config.FEATURES,
        "required_columns": config.REQUIRED_COLUMNS,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_training_rows": int(len(data)),
        "sklearn_version": sklearn.__version__,
        "test_metrics": test_metrics,
    }
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, config.MODEL_PATH)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cv_results.round(4).to_csv(config.CV_RESULTS_PATH, index=False)
    test_table.to_csv(config.TEST_PREDICTIONS_PATH, index=False)
    new_records.drop(columns=[config.TARGET]).to_csv(config.NEW_RECORDS_PATH, index=False)
    new_records[["product_id", "name", config.TARGET]].to_csv(config.NEW_RECORDS_ANSWERS_PATH, index=False)
    metrics = {
        "task_type": config.TASK_TYPE,
        "target": config.TARGET,
        "rows": {"raw": len(raw), "clean": len(clean), "new_records_set_aside": len(new_records),
                 "train": len(X_train), "test": len(X_test)},
        "rows_removed": removed,
        "chosen_model": best_name,
        "cross_validation": cv_results.round(4).to_dict(orient="records"),
        "test": test_metrics,
        "test_baseline_median": baseline_metrics,
        "test_median_price_kzt": float(y_test.median()),
        "model_path": str(config.MODEL_PATH.relative_to(config.PROJECT_ROOT)),
    }
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Saved %s, %s, %s", config.MODEL_PATH.name, config.METRICS_PATH.name, config.CV_RESULTS_PATH.name)
    return metrics
