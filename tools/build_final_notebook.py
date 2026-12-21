"""Build final_project.ipynb (final project report, parts A-G).

Usage (from the project root, with the venv):
    python tools/build_final_notebook.py final_project.ipynb
    jupyter nbconvert --to notebook --execute --inplace final_project.ipynb
"""
import sys
from pathlib import Path

import nbformat as nbf

out_path = Path(sys.argv[1])
cells = []
md = lambda text: cells.append(nbf.v4.new_markdown_cell(text.strip()))
code = lambda text: cells.append(nbf.v4.new_code_cell(text.strip()))

# ---------------------------------------------------------------------------
md("""
# Final Project: Air Conditioner Prices on Kaspi.kz — from Scraped Data to a Prediction Model

**Target:** `price_kzt`, the lowest offer price of a wall-mounted split system in Almaty, in tenge.
**Task type:** regression (the target is a number).
**Final model:** Ridge regression on log(price), chosen by 5-fold cross-validation (Part D).

Every step calls the functions of the project modules, the same ones that `python pipeline.py run-all` runs:

| Module | Stage |
|---|---|
| `src/scraper.py` (+ `parser.py`, `config.py`) | 1. scraping (weekly task 1) |
| `src/prepare.py` | 2. `clean_rows()` and `prepare()`: types, wrong units, impossible values, new features |
| `src/model.py` | the scikit-learn pipeline (capping, imputation, encoding, scaling) and the compared models |
| `src/train.py` | 3–5. split, cross-validation, test metrics, saving `models/model.joblib` |
| `src/predict.py` | 6. predictions for a new file or one record |
| `pipeline.py` | one command for all stages |
""")
code('''
import sys
import json
import subprocess
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src import config, eda, model, predict, prepare, train

P = eda.PALETTE
BLUE, ORANGE, AQUA, GREY = P["blue"], P["orange"], P["aqua"], P["unknown"]
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
    "grid.color": P["grid"], "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": P["text_secondary"], "xtick.color": P["text_secondary"],
    "ytick.color": P["text_secondary"], "text.color": P["text"], "legend.frameon": False,
})
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)
kzt = mticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k")


def save(fig, name):
    fig.savefig(FIGURES_DIR / f"final_{name}.png")
''')

# ---------------------------------------------------------------------------
md("""
## Part A. Data and problem statement

**Source.** The data were scraped from **Kaspi.kz**, the largest marketplace in Kazakhstan, category *Кондиционеры*, city Almaty, with Kaspi's filters *split system* + *wall-mounted*. Collection ran on 2026-11-30 (1,000 products) and 2026-12-03 (827 products), which is the whole Almaty catalog for these filters. Tools: `requests` for the JSON endpoints the catalog page itself calls, `BeautifulSoup` + `json` for the specifications embedded in each product page. No browser is needed, so the scraper is light and polite: one request every 10 s (`Crawl-delay` of robots.txt). Details: [`notebooks/01_data_scraping.ipynb`](notebooks/01_data_scraping.ipynb) and [`reports/data_dictionary.md`](reports/data_dictionary.md) (weekly task 1).

**Task.** *Predict the price of a wall-mounted air conditioner in Almaty from its brand and technical specifications (room area, capacity, energy efficiency, inverter, Wi-Fi, outdoor unit weight, operating temperatures, bundle).*

**Who could use it.** A buyer can check whether an offer is overpriced for its specifications; a seller can price a new listing; a shop can find listings whose price does not match the product.

**Task type: regression.** The price is a continuous number in tenge, so we predict the number itself (and judge the error in tenge), not a class.

**Rating, reviews and number of sellers are not used.** A new listing has none of them yet, and they describe demand, not the product.
""")
md("""
### A.1 Fixing types and obvious errors

These steps follow fixed rules and learn nothing from the data, so they are applied to the whole table before the analysis (weekly task 3):

* `clean_rows()`: exact and `product_id` duplicates, rows without a price, cold-room refrigeration units (out of scope) and a 14,999 KZT listing whose specifications contradict each other;
* `prepare()`: text → numbers, booleans → "yes"/"no", capacity entered in thousands or watts rescaled, power in kW rescaled, impossible values (cooling power that contradicts the capacity, a 16–32 °C thermostat range stored as the operating range, 5 dB noise) → NaN, refrigerant and colour spellings unified, and the new features of Part C.
""")
code('''
raw = train.load_raw(config.RAW_CSV_PATH)
clean, removed = prepare.clean_rows(raw)
data_all = prepare.prepare(clean)
print(f"raw: {raw.shape[0]} rows x {raw.shape[1]} columns -> clean: {len(clean)} rows")
pd.Series(removed, name="rows removed").to_frame()
''')
code('''
fixes = pd.DataFrame({
    "capacity changed (units repaired or estimated from area)":
        (pd.to_numeric(clean["cooling_capacity_btu"], errors="coerce") != data_all["cooling_capacity_btu"]).sum(),
    "noise set to NaN": (clean["noise_level_db"].notna() & data_all["noise_level_db"].isna()).sum(),
    "min. temperature set to NaN (setpoint range)":
        (clean["min_operating_temp_c"].notna() & data_all["min_operating_temp_c"].isna()).sum(),
    "cooling consumption set to NaN (impossible efficiency)":
        (clean["cooling_consumption_w"].notna() & data_all["cooling_consumption_w"].isna()).sum(),
}, index=["rows"]).T
fixes
''')
md("""
About 15 % of the capacities (273 products) were missing, impossible or entered in the wrong unit. A missing capacity is estimated as room area × 341 BTU/h per m², the market rule "1 kW of cooling per 10 m²". This is a fixed constant, not a statistic of the data, so it can be used before the split.
""")
md("### A.2 Data dictionary (columns used by the model)")
code('''
dictionary = [
    ("price_kzt", "number", "TARGET: lowest offer price in Almaty", "KZT"),
    ("room_area_m2", "number", "recommended room area", "m²"),
    ("cooling_capacity_btu", "number", "cooling capacity (repaired; estimated from area if missing)", "BTU/h"),
    ("eer", "number", "NEW: capacity / power consumption (energy efficiency ratio)", "W/W"),
    ("energy_class_rank", "number", "NEW: energy class D=1 ... A+++=7", "rank"),
    ("noise_level_db", "number", "maximum noise of the indoor unit", "dB"),
    ("min_operating_temp_c", "number", "lowest outdoor temperature of operation", "°C"),
    ("outdoor_unit_weight_kg", "number", "NEW: outdoor unit weight from the raw specifications", "kg"),
    ("max_pipe_length_m", "number", "NEW: maximum pipe length from the raw specifications", "m"),
    ("n_extra_functions", "number", "NEW: number of listed extra modes and functions", "count"),
    ("low_temp_heating", "0/1", "NEW: heats and works at -15 °C or colder", "flag"),
    ("kit_in_name", "0/1", "NEW: installation kit in the listing name", "flag"),
    ("gift_in_name", "0/1", "NEW: another appliance bundled as a gift", "flag"),
    ("brand", "category", "manufacturer brand (120 values)", "-"),
    ("inverter", "category", "inverter compressor: yes / no / missing", "-"),
    ("wifi", "category", "Wi-Fi / smartphone control", "-"),
    ("heating_supported", "category", "heating mode", "-"),
    ("dehumidification", "category", "dry mode", "-"),
    ("refrigerant", "category", "R32 / R410A / other / unknown", "-"),
    ("country_group", "category", "NEW: china / other / unknown", "-"),
    ("color_group", "category", "white / black / grey_silver / other", "-"),
]
table = pd.DataFrame(dictionary, columns=["column", "type", "meaning", "unit"])
table["example"] = [data_all[c].dropna().iloc[0] for c in table["column"]]
table["missing %"] = [round(data_all[c].isna().mean() * 100, 1) for c in table["column"]]
print(f"{len(data_all)} records, {len(config.FEATURES)} features "
      f"({len(config.NUMERIC_FEATURES) + len(config.BINARY_FEATURES)} numeric, {len(config.CATEGORICAL_FEATURES)} categorical)")
table
''')
md("""
The data meet the minimum requirements: 1,824 records after cleaning and 20 features (12 numeric or 0/1 and 8 categorical). Gaps remain in several features; they are filled inside the model pipeline (Part C), not here.
""")

# ---------------------------------------------------------------------------
md("""
## Part B. Exploratory analysis focused on the target

The full EDA with 14 plots is in `notebooks/02_eda.ipynb` (weekly task 2). Here only the plots that help to predict the price are kept.
""")
code('''
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
sns.histplot(data_all["price_kzt"], bins=60, ax=axes[0], color=BLUE, edgecolor="white", linewidth=0.4)
axes[0].xaxis.set_major_formatter(kzt)
axes[0].set(xlabel="Price, KZT", ylabel="Products", title="Price")
axes[0].axvline(data_all["price_kzt"].median(), color=ORANGE, linewidth=2)
axes[0].text(data_all["price_kzt"].median(), axes[0].get_ylim()[1] * 0.92,
             f"  median {data_all['price_kzt'].median():,.0f}", color=P["text_secondary"], fontsize=9)
sns.histplot(np.log(data_all["price_kzt"]), bins=60, ax=axes[1], color=BLUE, edgecolor="white", linewidth=0.4)
axes[1].set(xlabel="ln(price in KZT)", ylabel="Products", title="Logarithm of price")
fig.suptitle("B1. Distribution of the target", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "B1_target")
plt.show()
print(f"skewness: price {data_all['price_kzt'].skew():.2f}, ln(price) {np.log(data_all['price_kzt']).skew():.2f}")
''')
md("""
**Conclusion.** The price is strongly right-skewed (a long tail up to 2 million KZT), while ln(price) is almost symmetric. A linear model of ln(price) treats a 10 % error the same at every price level; this is tested as an improvement in Part D.
""")
code('''
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, column, label in [(axes[0], "room_area_m2", "Room area, m²"),
                          (axes[1], "outdoor_unit_weight_kg", "Outdoor unit weight, kg")]:
    ax.scatter(data_all[column], data_all["price_kzt"], s=12, alpha=0.45, color=BLUE, edgecolors="none")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(kzt)
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    rho = data_all[[column, "price_kzt"]].corr(method="spearman").iloc[0, 1]
    ax.set(xlabel=label, title=f"{label.split(',')[0]} (Spearman ρ = {rho:.2f})")
axes[0].set_ylabel("Price, KZT (log scale)")
fig.suptitle("B2. Price against two numeric features", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "B2_numeric")
plt.show()
''')
md("""
**Conclusion.** Price grows with room area and with the weight of the outdoor unit (bigger compressor and heat exchanger), with a similar strength (ρ ≈ 0.6). The vertical spread at the same area is large (often 2–3×), so size alone cannot explain the price; brand and technology must add the rest.
""")
code('''
top_brands = data_all["brand"].value_counts().head(10).index
subset = data_all[data_all["brand"].isin(top_brands)]
order = subset.groupby("brand")["price_kzt"].median().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(10, 4.2))
sns.boxplot(data=subset, x="brand", y="price_kzt", order=order, ax=ax, color=BLUE, fliersize=2,
            boxprops={"alpha": 0.8}, medianprops={"color": "white"})
ax.yaxis.set_major_formatter(kzt)
ax.set(xlabel="Brand (10 brands with most products)", ylabel="Price, KZT",
       title="B3. Price by brand")
plt.xticks(rotation=20)
save(fig, "B3_brand")
plt.show()
print("median price by brand:", subset.groupby("brand")["price_kzt"].median().sort_values().astype(int).to_dict())
''')
md("""
**Conclusion.** Median prices of the ten largest brands differ by almost two times, from about 190,000–200,000 KZT (Hausberg, TCL, ALMACOM) to 300,000–360,000 KZT (Gree, CENTEK), and the boxes overlap only partly. Brand is a strong categorical predictor and must be one-hot encoded.
""")
code('''
cols = config.NUMERIC_FEATURES + config.BINARY_FEATURES + ["price_kzt"]
corr = data_all[cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(9, 7.5))
cmap = sns.blend_palette(P["diverging"], as_cmap=True)
sns.heatmap(corr, cmap=cmap, vmin=-1, vmax=1, center=0, annot=True, fmt=".2f", annot_kws={"size": 7},
            linewidths=0.5, linecolor="white", cbar_kws={"label": "Spearman correlation"}, ax=ax)
ax.set_title("B4. Correlation of numeric features and price")
save(fig, "B4_heatmap")
plt.show()
''')
md("""
**Conclusion.** The strongest correlates of price are outdoor unit weight (0.64), room area (0.62) and capacity (0.61), and they are strongly correlated with each other (area–capacity 0.96, both with weight about 0.73). This collinearity makes single coefficients unstable, which is one reason to try Ridge regularisation. Efficiency (EER, energy class) and low-temperature heating add weaker, independent signals.
""")
code('''
raw_features = ["cooling_capacity_btu", "room_area_m2", "cooling_consumption_w", "energy_efficiency_class",
                "noise_level_db", "min_operating_temp_c", "inverter", "wifi", "dehumidification",
                "refrigerant", "country_of_origin", "brand"]
missing_raw = raw[raw_features].isna().mean().mul(100).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(missing_raw.index, missing_raw, color=[ORANGE if v > 30 else BLUE for v in missing_raw], height=0.65)
for y, v in enumerate(missing_raw):
    ax.text(v + 0.8, y, f"{v:.1f}%", va="center", fontsize=8.5, color=P["text_secondary"])
ax.set(xlabel="Missing values in the raw data, % of products", xlim=(0, 50),
       title="B5. Missing values per column, before cleaning")
ax.grid(axis="y", visible=False)
save(fig, "B5_missing")
plt.show()
''')
md("""
**Conclusion.** Brand and room area are always filled (they are the required inputs for a prediction). Operating temperature, country and dehumidification are missing for a third or more of the products, because sellers fill product cards differently; these gaps need a strategy that keeps the information "not published" (Part C).
""")

# ---------------------------------------------------------------------------
md("""
## Part C. Preprocessing without data leakage

### C.1 New features (made in `prepare()`, row by row)

| Feature | Why it could help |
|---|---|
| `eer` = capacity / consumption | efficient units use better compressors and cost more |
| `energy_class_rank` | the official efficiency label as an ordered number |
| `outdoor_unit_weight_kg` | weight ≈ size of compressor and heat exchanger, a proxy for build quality |
| `low_temp_heating` | units that heat at −15 °C and below are heat pumps for the Kazakh winter |
| `max_pipe_length_m` | longer pipes = more powerful compressor, more installation options |
| `n_extra_functions` | more listed functions (ionizer, self-cleaning, …) ~ higher model line |
| `kit_in_name`, `gift_in_name` | bundles: an included installation kit or a gift usually marks a cheaper mass-market offer |
| `country_group` | country of production grouped to china / other / unknown |

### C.2 Train/test split before anything is fitted

20 products were set aside first as "new records" for Part F (`data/new_records.csv`, without the price). The remaining products are split 80 / 20 with a fixed `random_state`.
""")
code('''
pool, new_records = train.set_aside_new_records(clean)
data = prepare.prepare(pool)
X_train, X_test, y_train, y_test = train.split(data)
print(f"set aside: {len(new_records)} | train: {len(X_train)} | test: {len(X_test)} | random_state = {config.RANDOM_STATE}")
''')
md("""
### C.3 Missing values: strategy per column (`SimpleImputer` inside the pipeline)

| Columns | Strategy | Why |
|---|---|---|
| numeric (`eer`, temperatures, weight, pipe length, noise, energy rank) | **median** + **missing indicator** (`add_indicator=True`) | median is robust to the skewed values; the indicator keeps "the seller did not publish it", which is not random (it depends on the seller) |
| 0/1 flags | most frequent | they are complete after `prepare()`; the imputer only protects new data |
| yes/no and categories (`inverter`, `wifi`, `dehumidification`, …) | constant **"unknown"** | "not published" is its own category; guessing "no" would hide that |
| `brand`, `room_area_m2` | required | a prediction is refused with a clear message if they are missing |

Rows are not dropped for missing values: only 19 % of the products have all technical columns, and the gaps depend on the brand.
""")
code('''
print("missing values in the training set (before the pipeline):")
X_train.isna().sum()[lambda s: s > 0].to_frame("missing").assign(pct=lambda d: (d["missing"] / len(X_train) * 100).round(1))
''')
md("""
### C.4 Outliers: cap with limits learned on the training set

The target is not capped: the expensive units are real products, and the log target (Part D) reduces their influence. **Features** are capped by `IQRCapper` (`src/model.py`): `fit()` computes Q1 − 3·IQR and Q3 + 3·IQR on the training set, `transform()` clips any data to these limits, and the limits are saved inside `model.joblib`. A factor of 3 (instead of 1.5) only cuts extreme values: the remaining entry errors, not the ordinary tails.
""")
code('''
capper = model.IQRCapper().fit(X_train[config.NUMERIC_FEATURES])
limits = pd.DataFrame({"lower": capper.lower_, "upper": capper.upper_}, index=config.NUMERIC_FEATURES)
capped = pd.DataFrame(capper.transform(X_train[config.NUMERIC_FEATURES]), columns=config.NUMERIC_FEATURES,
                      index=X_train.index)
limits["values capped (train)"] = (capped != X_train[config.NUMERIC_FEATURES]).sum() - X_train[config.NUMERIC_FEATURES].isna().sum()
limits.round(2)
''')
code('''
show = ["eer", "min_operating_temp_c", "outdoor_unit_weight_kg", "max_pipe_length_m"]
fig, axes = plt.subplots(1, len(show), figsize=(12, 3.6))
for ax, column in zip(axes, show):
    long = pd.DataFrame({"before": X_train[column], "after": capped[column]}).melt(var_name="", value_name=column)
    sns.boxplot(data=long, x="", y=column, ax=ax, hue="", palette=[GREY, BLUE], fliersize=2, legend=False)
    ax.set_title(column, fontsize=10)
    ax.set_ylabel("")
fig.suptitle("C1. Training-set features before and after capping (limits learned on the training set)",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "C1_capping")
plt.show()
''')
md("""
**Conclusion.** Capping changes 47 values in the training set: 37 implausible efficiencies (EER above 4.2 or below 2.4), 5 minimum temperatures, 2 unit weights and 3 pipe lengths. The boxes themselves do not change. These few points can no longer pull a linear coefficient.
""")
md("""
### C.5 Categorical features, scaling and the whole pipeline

* `brand`: `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=k)`: brands with fewer than k training products share one "infrequent" column, and **a brand never seen in training goes to the same column** instead of crashing.
* other categories: `SimpleImputer("unknown")` + `OneHotEncoder(handle_unknown="ignore")`.
* numeric features: `StandardScaler` (mean and standard deviation from the training set), so the coefficients are comparable; 0/1 flags are not scaled.

All steps are put together in one `Pipeline` with a `ColumnTransformer` (`model.build_preprocessor()`), so exactly the same steps run on the training set, the test set and new data.
""")
code('''
pipe = model.candidate_models()["ridge_log_all_brands"]
pipe
''')
code('''
prep = model.build_preprocessor(min_brand_products=1).fit(X_train)
print("columns after preprocessing:", prep.transform(X_train).shape[1])
unseen = prepare.prepare(pd.DataFrame([{"brand": "BrandNeverSeen", "room_area_m2": 30}]))[config.FEATURES]
brand_cols = [i for i, n in enumerate(prep.get_feature_names_out()) if n.startswith("brand__")]
print("unseen brand -> sum of brand columns:", prep.transform(unseen)[0, brand_cols].sum())
''')

# ---------------------------------------------------------------------------
md("""
## Part D. Modelling

Five models are compared with **5-fold cross-validation on the training set** (`train.cross_validate_models`). All of them use the same preprocessing pipeline.

1. **Baseline:** `DummyRegressor(strategy="median")` always predicts the median training price.
2. **Main model:** `LinearRegression`.
3. **Improvement 1:** the same on **ln(price)** (`TransformedTargetRegressor`, predictions are converted back with exp, so every MAE is in KZT).
4. **Improvement 2:** **Ridge** on ln(price), alpha chosen by `RidgeCV` from 0.01 to 1000.
5. **Improvement 3:** Ridge on ln(price) where **every brand** has its own column (k = 1 instead of 20); Ridge shrinks the coefficients of brands with few products.
""")
code('''
models = model.candidate_models()
cv_results = train.cross_validate_models(models, X_train, y_train)
comments = {
    "baseline_median": "starting point",
    "linear": "much better than the baseline",
    "linear_log_target": "log target: lower MAE",
    "ridge_log_target": "regularisation alone changes little",
    "ridge_log_all_brands": "every brand separately: best",
}
results = pd.DataFrame({
    "model": cv_results["model"],
    "MAE, CV (KZT)": [f"{m:,.0f} ± {s:,.0f}" for m, s in zip(cv_results["mae_mean"], cv_results["mae_std"])],
    "RMSE, CV (KZT)": [f"{m:,.0f} ± {s:,.0f}" for m, s in zip(cv_results["rmse_mean"], cv_results["rmse_std"])],
    "R², CV": [f"{m:.3f} ± {s:.3f}" for m, s in zip(cv_results["r2_mean"], cv_results["r2_std"])],
    "comment": cv_results["model"].map(comments),
})
best_name = train.choose_model(cv_results)
print("chosen by the lowest cross-validation MAE:", best_name)
results
''')
code('''
alpha = models[best_name].fit(X_train, y_train).named_steps["model"].regressor_.alpha_
gain = cv_results.set_index("model")["mae_mean"]
print(f"alpha chosen by RidgeCV: {alpha:g}")
print(f"MAE improvement over the baseline: {gain['baseline_median'] - gain[best_name]:,.0f} KZT "
      f"({1 - gain[best_name] / gain['baseline_median']:.0%})")
print(f"improvement of the final model over plain linear regression: {gain['linear'] - gain[best_name]:,.0f} KZT; "
      f"CV standard deviation of MAE: ~{cv_results['mae_std'].mean():,.0f} KZT")
''')
md("""
**Conclusion.** Every linear model halves the error of the baseline; that difference is many times larger than the cross-validation spread. The log target and the separate brand columns each lower the MAE further. The final model's gain over plain linear regression (~8,000 KZT) is about the size of one standard deviation of the fold scores, so it is a consistent but moderate improvement. R² varies a lot between folds because a few very expensive products land in different folds. **The final model is chosen by cross-validation only;** the test set has not been used yet.
""")

# ---------------------------------------------------------------------------
md("""
## Part E. Evaluation and interpretation

The chosen model is fitted on the whole training set and evaluated **once** on the test set.
""")
code('''
final = models[best_name].fit(X_train, y_train)
baseline = models["baseline_median"].fit(X_train, y_train)
pred = final.predict(X_test)
test_metrics = train.regression_metrics(y_test, pred)
base_metrics = train.regression_metrics(y_test, baseline.predict(X_test))
pd.DataFrame({"final model": test_metrics, "baseline (median)": base_metrics}).T.assign(
    mape=lambda d: (d["mape"] * 100).round(1)).round({"mae": 0, "rmse": 0, "r2": 3})
''')
code('''
# Check: MAE and RMSE computed by hand with NumPy are the same as scikit-learn's
errors = pred - y_test.to_numpy()
print(f"MAE  numpy {np.mean(np.abs(errors)):,.0f} | sklearn {mean_absolute_error(y_test, pred):,.0f}")
print(f"RMSE numpy {np.sqrt(np.mean(errors ** 2)):,.0f} | sklearn {np.sqrt(mean_squared_error(y_test, pred)):,.0f}")
typical = y_test.median()
print(f"median test price: {typical:,.0f} KZT -> MAE is {test_metrics['mae'] / typical:.0%} of a typical price")
print(f"median absolute error: {np.median(np.abs(errors)):,.0f} KZT; "
      f"share of products within ±20 %: {np.mean(np.abs(errors) / y_test <= 0.2):.0%}")
''')
md("""
**In plain words.** On average the predicted price differs from the real Kaspi price by about **50,000 KZT**, about 22 % of a typical price (232,000 KZT), against about 106,000 KZT for the baseline that always guesses the median. The mean percentage error (MAPE) is about 16 %, and for a typical product the error is smaller still: the median error is about 25,000 KZT, and 71 % of the products are predicted within ±20 %. RMSE (~117,000 KZT) is more than twice the MAE because a few very expensive units have very large errors. R² ≈ 0.55: the model explains about half of the price variation; the other half is brand image, model line and seller pricing that the specifications do not show.
""")
code('''
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
ax = axes[0]
ax.scatter(y_test, pred, s=14, alpha=0.6, color=BLUE, edgecolors="none")
lims = [80_000, 2_100_000]
ax.plot(lims, lims, color=ORANGE, linewidth=2, label="perfect prediction")
ax.set(xscale="log", yscale="log", xlim=lims, ylim=lims, xlabel="Actual price, KZT (log scale)",
       ylabel="Predicted price, KZT (log scale)", title="Predicted vs actual (test set)")
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(kzt)
    axis.set_minor_formatter(mticker.NullFormatter())
ax.legend(loc="upper left")
ax = axes[1]
ax.scatter(pred, y_test - pred, s=14, alpha=0.6, color=BLUE, edgecolors="none")
ax.axhline(0, color=ORANGE, linewidth=2)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(kzt)
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
ax.yaxis.set_major_formatter(kzt)
ax.set(xlabel="Predicted price, KZT (log scale)", ylabel="Residual = actual − predicted, KZT",
       title="Residuals vs predicted (test set)")
fig.suptitle("E1. Final model on the test set", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "E1_test")
plt.show()
''')
md("""
**Conclusion.** Most points lie close to the diagonal between 100,000 and 500,000 KZT. The residuals grow with the price (a funnel shape): the model is relatively accurate in the mass market and less precise for expensive units, where it mostly **underestimates** (large positive residuals). That is typical of premium products whose price is driven by the brand and model line more than by the published specifications.
""")
code('''
errors_table = data.loc[X_test.index, ["name", "brand", "room_area_m2", "inverter", "price_kzt"]].assign(
    predicted=pred.round(-2), error=(pred - y_test).round(-2))
errors_table["abs_error"] = errors_table["error"].abs()
top5 = errors_table.nlargest(5, "abs_error").drop(columns="abs_error")
top5["training products of this brand"] = top5["brand"].map(X_train["brand"].value_counts()).fillna(0).astype(int)
top5
''')
md("""
**What the 5 largest errors have in common.** All are **underestimated expensive units** (590,000–2,000,000 KZT): two Daikin, a Daichi, an LG and a Newtek glass-panel design model. Daikin has a single product in the training set, so Ridge shrinks its brand coefficient strongly. LG and Daichi sell both ordinary and premium lines, so the brand average is too low for the premium line. The specifications of all five look like ordinary 9,000–18,000 BTU units: the model cannot see a "premium line" or a design panel in the published specifications.

**Is the error small enough to be useful?** For the mass market (100,000–400,000 KZT, most products) yes: a typical error of 15–20 % is good enough to flag an overpriced offer or to suggest a starting price. For premium brands the model should not be trusted alone.
""")
code('''
coefs = model.coefficients(final)
median_price = y_train.median()
coefs["approx. KZT at median price"] = (coefs["effect_pct"] / 100 * median_price).round(-2)
coefs["feature"] = coefs["feature"].str.replace(r"^(num|bin|cat|brand)__", "", regex=True)
cols = ["feature", "one_unit_means", "coef", "effect_pct", "approx. KZT at median price"]
print(f"ln(price) model: effect_pct = exp(coef) - 1; median training price {median_price:,.0f} KZT")
print("Top 5 positive coefficients")
display(coefs.nlargest(5, "coef")[cols].round(3))
print("Top 5 negative coefficients")
display(coefs.nsmallest(5, "coef")[cols].round(3))
''')
code('''
print("Effects of the numeric features and flags (brands excluded):")
non_brand = coefs[~coefs["feature"].str.startswith("brand_")]
non_brand.reindex(non_brand["coef"].abs().sort_values(ascending=False).index)[cols].head(12).round(3)
''')
md("""
**How to read the coefficients.** The model predicts ln(price), so a coefficient means a **percentage** change: exp(coef) − 1, all other features being equal. Numeric features are scaled, so "one unit" is one standard deviation of the training set, shown in real units in `one_unit_means`. The KZT column converts the percentage at the median price.

* The five largest positive and the five largest negative coefficients are all **brands**. Daikin, Aceline, Viomi, CMG and CENTEK are 55–78 % more expensive than an average brand with the same specifications (about +125,000 to +176,000 KZT at the median price). SAMGA, Almagreen, SNOWCAP, Бирюса and Acron are 22–26 % cheaper. Most of these brands have only 1–5 training products, so their coefficients are uncertain; CENTEK (55 products) and SNOWCAP (31) are reliable.
* Among the specifications, **room area** has the largest effect: +1 SD (+17 m²) raises the price by about 24 % (≈ +54,000 KZT). A higher energy class (+1 class ≈ +8 %), an inverter (+8 % for "yes") and a heavier outdoor unit (+7.8 kg ≈ +6 %) also add a premium. A white unit is about 11 % cheaper than the same unit in another colour.
* **Unexpected signs** are possible because the size features are collinear (heatmap B4): capacity and area share their effect, so one of them can get a small or even negative coefficient although each alone is positively related to price. The coefficients describe the effect *given the others*, not the simple correlation.
* `kit_in_name` is slightly negative (−2 %): its simple correlation with price is −0.17, but most of that is explained by the cheaper brands that sell bundles, so little remains once the brand is in the model.
""")

# ---------------------------------------------------------------------------
md("""
## Part F. Automated pipeline and predictions for new data

All stages run with one command; the notebook only calls the same functions. The commands below are run from the notebook as a check (`--skip-scrape` because a full scrape of ~1,830 products takes about 6 hours at one request per 10 s).

| Command | What it does |
|---|---|
| `python pipeline.py run-all` | scrape (respects robots.txt; `--ignore-visit-time` to skip the Visit-time wait) → prepare → cross-validate → test → refit on all records → `models/model.joblib`, `reports/metrics.json`, `reports/cv_results.csv` |
| `python pipeline.py run-all --skip-scrape` | the same with the existing raw CSV |
| `python pipeline.py predict --file data/new_records.csv --out reports/predictions.csv` | predictions for a new file in the raw scraped format |
| `python pipeline.py predict --record brand=Midea room_area_m2=35 ...` | prediction for one record typed by hand |
""")
code('''
def run(*args):
    result = subprocess.run([sys.executable, "pipeline.py", *args], cwd=PROJECT_ROOT, capture_output=True, text=True)
    print(result.stdout[-1500:] + result.stderr[-600:])
    print("exit code:", result.returncode)


run("run-all", "--skip-scrape")
''')
code('''
bundle = predict.load_model()
print({k: v for k, v in bundle.items() if k not in ("pipeline", "features")})
''')
md("""
`model.joblib` stores the whole fitted pipeline: the capping limits, the medians of the imputers, the categories of the encoders, the means and standard deviations of the scaler and the Ridge coefficients, all learned on the data the model was fitted on. It also stores the feature list and the required columns. `predict` therefore needs only `prepare()` (fixed rules) and this file: no cleaning code is copied.
""")
code('''
run("predict", "--file", "data/new_records.csv", "--out", "reports/predictions.csv")
''')
code('''
predictions = pd.read_csv(PROJECT_ROOT / "reports/predictions.csv", dtype={"product_id": "string"})
answers = pd.read_csv(config.NEW_RECORDS_ANSWERS_PATH, dtype={"product_id": "string"})
check = predictions[["product_id", "name", "predicted_price_kzt"]].merge(answers[["product_id", "price_kzt"]])
check["error_pct"] = ((check["predicted_price_kzt"] - check["price_kzt"]) / check["price_kzt"] * 100).round(1)
print(f"new records: MAE {np.mean(np.abs(check['predicted_price_kzt'] - check['price_kzt'])):,.0f} KZT, "
      f"median |error| {check['error_pct'].abs().median():.1f} %")
check.head(10)
''')
md("""
The 20 records set aside before training behave like the test set (same order of error), so the saved model generalises to records it has never seen. Their real prices are only in `data/new_records_answers.csv`; the input file has no price column.
""")
code('''
run("predict", "--record", "brand=Midea", "room_area_m2=35", "cooling_capacity_btu=12000",
    "inverter=true", "wifi=true", "energy_efficiency_class=A++")
run("predict", "--record", "brand=Midea", "room_area_m2=35", "cooling_capacity_btu=12000",
    "inverter=false", "wifi=false", "energy_efficiency_class=A")
''')
code('''
run("predict", "--record", "cooling_capacity_btu=12000")             # required column missing
run("predict", "--record", "brand=LG", "area=35")                    # unknown column name
''')
md("""
The same Midea unit is predicted noticeably cheaper without inverter, Wi-Fi and with class A, which matches the coefficients. Wrong input gives a one-line message and exit code 1 instead of a traceback.
""")

# ---------------------------------------------------------------------------
md("""
## Part G. Conclusions

The price of a wall-mounted air conditioner on Kaspi.kz in Almaty can be predicted from its brand and specifications with a mean absolute error of about **50,000 KZT (MAPE ≈ 16 %)**, against about **106,000 KZT** for the baseline that always predicts the median price. The final model is a **Ridge regression on ln(price)** with every brand one-hot encoded, chosen by 5-fold cross-validation among five models and evaluated once on a test set of 361 products (R² ≈ 0.55). The most important information is the **brand**, the **size** of the unit (room area / capacity / outdoor unit weight) and the **technology** (inverter, energy efficiency, low-temperature heating). The model is useful for the mass market, but it underestimates premium brands with few products, whose price depends on the model line rather than on published specifications.

**Limitations.** The data are one snapshot of one city (2026-11-30 and 2026-12-03) and show the lowest current offer, not a list price. Kaspi shows only products that sellers list, and sellers fill the specifications differently (many gaps and entry errors). Some brands have only 1–3 products, and the same model in another colour or bundle can be in both training and test sets, which makes the test score slightly optimistic.

**Next steps.** Group the split by model so that variants of one model stay together; extract the model line (e.g. "Artcool", "Perfera") from the name; scrape other cities and repeat the collection over time to measure seasonality; try tree-based models (Week 14+) that can capture brand × size interactions.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}
out_path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out_path)
print("written", out_path, len(cells), "cells")
