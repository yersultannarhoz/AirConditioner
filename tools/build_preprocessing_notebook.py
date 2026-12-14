"""Build notebooks/03_preprocessing.ipynb (Week 13: data preprocessing).

Usage (from the project root, with the venv):
    python tools/build_preprocessing_notebook.py notebooks/03_preprocessing.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/03_preprocessing.ipynb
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
# Week 13 — Data Preprocessing
## Air Conditioner Market Analysis and Price Prediction in Kazakhstan

Input: `data/raw/air_conditioners_raw.csv`, the 1,827 wall-mounted split systems collected from Kaspi.kz in Week 11 and explored in Week 12. The raw file is **not changed**; results go to `data/processed/`.

**Task 8**

| # | Task | Section |
|---|---|---|
| 1 | Outliers | 4 |
| 2 | Missing values: deletion, zero fill, mean fill, default values | 5 |
| 3 | Categorical data | 6 |
| 4 | New features from existing ones | 7 |

The order follows Lecture 13 (slide 28): *profile → fix types and spelling → deduplicate → missing values (indicators first) → flag outliers → validate against a contract*. Every rule lives in `src/preprocessing.py` and is unit-tested in `tests/test_preprocessing.py`; this notebook shows each step with its effect, and also compares the alternatives for each decision.
""")

md("## 1. Setup")
code('''
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config, eda
from src import preprocessing as pp

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
P = eda.PALETTE
BLUE, ORANGE, AQUA, UNKNOWN = P["blue"], P["orange"], P["aqua"], P["unknown"]

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bdbdbd", "axes.grid": True, "grid.color": P["grid"], "grid.linewidth": 0.8,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": P["text_secondary"], "xtick.color": P["text_secondary"],
    "ytick.color": P["text_secondary"], "text.color": P["text"],
    "legend.frameon": False, "font.size": 10,
})
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)


def save(fig, name):
    fig.savefig(FIGURES_DIR / f"{name}.png")
    print("saved:", f"reports/figures/{name}.png")
''')

# ---------------------------------------------------------------------------
md("""
## 2. Profiling: the five quality dimensions (lecture slide 7)

`eda.load_eda_dataset` reads the raw CSV and only sets types (nullable booleans, ordered energy class). Each quality dimension becomes the share of rows that pass a rule.
""")
code('''
raw = eda.load_eda_dataset(config.RAW_CSV_PATH)
print(raw.shape)
raw[eda.BOOLEAN_COLUMNS + ["price_kzt", "cooling_capacity_btu", "energy_efficiency_class"]].dtypes
''')
code('''
spec_columns = ["cooling_capacity_btu", "cooling_power_w", "heating_power_w", "cooling_consumption_w",
                "heating_consumption_w", "noise_level_db", "min_operating_temp_c", "max_operating_temp_c"]
quality = pd.DataFrame({
    "completeness (cell is filled)": raw[spec_columns].notna().mean().mean(),
    "validity (capacity 5k-40k BTU, if filled)":
        raw["cooling_capacity_btu"].dropna().between(*pp.CAPACITY_RANGE_BTU).mean(),
    "validity (cooling power within 0.7-1.3x capacity, if filled)":
        ((raw["cooling_power_w"] / (raw["cooling_capacity_btu"] * pp.WATTS_PER_BTU))
         .dropna().between(*pp.COOLING_POWER_TO_CAPACITY).mean()),
    "uniqueness (product_id)": 1 - raw["product_id"].duplicated().mean(),
    "consistency (refrigerant in canonical spelling)":
        raw["refrigerant"].dropna().isin(["R 32", "R 410A"]).mean(),
    "timeliness (collected on or before today)":
        (pd.to_datetime(raw["scraped_at"], utc=True) <= pd.Timestamp.now(tz="UTC")).mean(),
}, index=["share of rows that pass"]).T
(quality * 100).round(1)
''')
md("""
**Observations**

* Uniqueness and timeliness are perfect: the scraper keyed every row by `product_id`.
* **Validity** is the main problem: 28 % of the published cooling power values do not match the capacity. Sellers type the power consumption, kilowatts or BTU into the "power" field.
* **Completeness** of the technical columns is about 75 %; 4 % of the refrigerant values use a non-canonical spelling ("R 410", "R136a").
""")

# ---------------------------------------------------------------------------
md("""
## 3. Scope, duplicates and empty columns

* **Exact duplicates** (all columns equal) and **key duplicates** (same `product_id`) are checked first.
* Same model under different `product_id`s (different colour or a bundle with an installation kit) are separate Kaspi listings with their own price, so they are kept.
* The EDA found two **Polair** cold-room refrigeration units and one listing at 14,999 KZT whose specifications contradict each other (7,000 BTU for 50 m²). These rows are **dropped** (lecture slide 18: "for obvious errors where the rest of the row is also unreliable").
""")
code('''
print("exact duplicates:", raw.duplicated(subset=[c for c in raw.columns if c != "scraped_date"]).sum())
print("duplicate product_id:", raw["product_id"].duplicated().sum())
print("same brand + model (different listings, kept):", raw.duplicated(["brand", "model"]).sum())
print("cheapest prices:", raw["price_kzt"].nsmallest(4).tolist())

log = []
df = pp.drop_rows(raw, log)
print(f"rows: {len(raw)} -> {len(df)}")
pd.DataFrame(log)
''')

# ---------------------------------------------------------------------------
md("""
## 4. Task 1 — Outliers

### 4.1 Price: IQR rule vs z-score (lecture slide 17)

Price is right-skewed (Week 12, Plot 2), so the rules are applied both to the price itself and to log(price).
""")
code('''
price, log_price = df["price_kzt"], np.log(df["price_kzt"])
detectors = {
    "IQR on price": ~price.between(*pp.iqr_bounds(price)),
    "z-score > 3 on price": pp.zscore_outliers(price),
    "IQR on log(price)": ~log_price.between(*pp.iqr_bounds(log_price)),
    "z-score > 3 on log(price)": pp.zscore_outliers(log_price),
}
pd.DataFrame({
    "outliers": {k: int(m.sum()) for k, m in detectors.items()},
    "low side": {k: int((m & (price < price.median())).sum()) for k, m in detectors.items()},
    "high side": {k: int((m & (price > price.median())).sum()) for k, m in detectors.items()},
})
''')
code('''
low, high = pp.iqr_bounds(price)
low_log, high_log = pp.iqr_bounds(log_price)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, values, (lo, hi), title, unit in [
    (axes[0], price / 1000, (low / 1000, high / 1000), "Price", "thousand KZT"),
    (axes[1], log_price, (low_log, high_log), "log(price)", "log KZT"),
]:
    inside = values.between(lo, hi)
    sns.histplot(values, bins=60, ax=ax, color=BLUE, edgecolor="white", linewidth=0.5)
    for bound in (lo, hi):
        ax.axvline(bound, color=ORANGE, linewidth=2)
    ax.set_title(f"{title}: {int((~inside).sum())} values outside the IQR fences")
    ax.set_xlabel(unit)
    ax.set_ylabel("products")
axes[0].text(high / 1000, axes[0].get_ylim()[1] * 0.9, "  Q3 + 1.5·IQR", color=P["text_secondary"], fontsize=9)
fig.suptitle("Plot 15. IQR fences on price and on log(price)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "15_price_outliers_iqr")
plt.show()
''')
md("""
**Observations**

* On the raw price the IQR rule flags 49 products, all on the expensive side (from ~575,000 KZT). Most are real premium and 24,000+ BTU units, not errors: the skew makes the upper fence too low.
* On log(price) the distribution is nearly symmetric and only 6 products are outside the fences (above ~935,000 KZT). The lower fence (~56,000 KZT) is below every remaining price, because the 14,999 KZT listing was already dropped. This is the rule used for the flag.
* On the raw price the z-score finds fewer outliers than the IQR rule (19 vs 49) because large values inflate the standard deviation (lecture slide 17: "the outlier hides itself"). On the symmetric log scale both rules agree. The unit test `test_zscore_misses_outlier_in_small_sample_but_iqr_finds_it` repeats the lecture's 10-value example.
""")

md("""
### 4.2 Drop, cap or flag (lecture slide 18)

The three strategies applied to log(price):
""")
code('''
strategies = {
    "original": log_price,
    "drop": log_price[log_price.between(low_log, high_log)],
    "cap (clip to fences)": log_price.clip(low_log, high_log),
}
summary = pd.DataFrame({name: {
    "rows": len(s), "mean price, KZT": np.exp(s).mean(), "median price, KZT": np.exp(s).median(),
    "min price, KZT": np.exp(s).min(), "max price, KZT": np.exp(s).max(), "std of log": s.std(),
} for name, s in strategies.items()}).T
summary.round(3)
''')
md("""
**Decision: flag.** The flagged products are real listings (premium brands, multi-split-ready 28,000+ BTU units; the cheapest legitimate units cost ~85,000 KZT). Dropping them would hide the expensive segment the model must learn; capping would change real prices. A `price_outlier` column is kept so Week 14 can compare models with and without these rows. The flag is computed from the price, so it is **not** a model feature (leakage, slide 25).
""")

md("""
### 4.3 Technical values: wrong units and impossible values

Outliers in technical columns are mostly typing mistakes. Where the unit is clear, the value is rescaled; otherwise it becomes NaN and is imputed in section 5. Physical relations make the checks precise:

* 1 BTU/h = 0.293 W, and the market norm is ~340 BTU/h per m² of room area (12,000 BTU for 35 m²).
* capacity `< 100` → written in thousands (×1000); capacity per m² below 150 but plausible after ×3.412 → written in **watts** (5,280 W = 18,000 BTU).
* power columns `< 20` → kilowatts (×1000); cooling power not within 0.7–1.3× the capacity → usually the consumption was typed instead.
* efficiency (capacity in W / consumption in W) outside 2–6 → impossible consumption.
* noise outside 15–70 dB; a minimum temperature above 10 °C is the thermostat setpoint range ("16–32"), not the outdoor range.
""")
code('''
before = df.copy()
df = pp.clean_capacity(df, log)
df = pp.clean_power(df, log)
df = pp.clean_noise_and_temperatures(df, log)
pd.DataFrame(log[3:])
''')
code('''
changed = before["cooling_capacity_btu"].ne(df["cooling_capacity_btu"]) & before["cooling_capacity_btu"].notna()
examples = pd.DataFrame({
    "name": before["name"].str[:45], "room_area_m2": before["room_area_m2"],
    "capacity before": before["cooling_capacity_btu"], "capacity after": df["cooling_capacity_btu"],
})[changed]
examples.groupby(examples["capacity after"].isna()).head(4)
''')
code('''
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
for ax, frame, title in [(axes[0], before, "Before: as published"), (axes[1], df, "After unit fixes")]:
    ok = frame["cooling_capacity_btu"].notna()
    ax.scatter(frame.loc[ok, "room_area_m2"], frame.loc[ok, "cooling_capacity_btu"] / 1000,
               s=14, color=BLUE, alpha=0.5, edgecolors="white", linewidths=0.3)
    area_line = np.linspace(10, 120, 50)
    ax.plot(area_line, area_line * 0.343, color=ORANGE, linewidth=2, label="343 BTU per m² (median)")
    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("Room area, m²")
axes[0].set_ylabel("Cooling capacity, thousand BTU/h (log scale)")
axes[0].legend(loc="lower right")
fixed = changed & df["cooling_capacity_btu"].notna()
axes[0].scatter(before.loc[fixed, "room_area_m2"], before.loc[fixed, "cooling_capacity_btu"] / 1000,
                s=24, facecolors="none", edgecolors=ORANGE, linewidths=1.2)
axes[0].annotate("entered in watts or in thousands\\n(orange rings, rescaled)", xy=(55, 5.3), xytext=(62, 0.4),
                 arrowprops={"arrowstyle": "-", "color": P["text_secondary"]}, fontsize=9,
                 color=P["text_secondary"])
fig.suptitle("Plot 16. Capacity vs room area before and after the unit fixes", x=0.01, ha="left",
             fontweight="bold")
fig.tight_layout()
save(fig, "16_capacity_unit_fixes")
plt.show()
''')
md("""
**Observations**

* 43 capacities were rescaled instead of deleted (5 in thousands, 38 in watts). After the fix, every point lies close to the 343 BTU/m² line.
* Only 3 capacities could not be repaired (e.g. 77,000 BTU for a "07" model, 36,000 BTU for 40 m²); they become NaN.
* Cooling power is the least reliable column: ~440 values contradict the capacity. Because a valid cooling power is just the capacity in watts, it is later rebuilt from the capacity.
""")

# ---------------------------------------------------------------------------
md("""
## 5. Task 2 — Missing values

### 5.1 Missing values in disguise and the missing pattern (slides 10–11)

Kaspi shows **rating 0** when nobody rated the product: a sentinel, converted to NaN before anything is filled. Then we check whether gaps are random.
""")
code('''
df = pp.clean_rating(df, log)
df = pp.clean_categories(df, log)
df = pp.extract_spec_features(df, log)

missing_cols = ["inverter", "wifi", "dehumidification", "cooling_capacity_btu", "cooling_consumption_w",
                "noise_level_db", "min_operating_temp_c", "country_of_origin", "rating"]
pattern = df[missing_cols].isna().groupby(eda.top_n_with_other(df["brand"], 6)).mean().mul(100).round(0)
pattern.loc["ALL"] = df[missing_cols].isna().mean().mul(100).round(0)
pattern
''')
md("""
**Observation.** Gaps depend strongly on the brand, i.e. on who created the product card (MAR, "missing at random given another column"). Dropping incomplete rows would remove whole brands, so deletion is used only where it is harmless.
""")

md("### 5.2 Deletion")
code('''
print("rows:", len(df))
print("rows left after dropna() on all columns:", len(df.dropna()))
print("rows left after dropna() on the technical columns:", len(df.dropna(subset=spec_columns)))
print("rows with a missing key (product_id, price, brand):",
      df[["product_id", "price_kzt", "brand"]].isna().any(axis=1).sum())

share_missing = df.isna().mean().sort_values(ascending=False)
print("\\ncolumns more than 90 % empty:", share_missing[share_missing > 0.9].index.tolist())
print("columns with one constant value:", [c for c in df.columns if df[c].nunique(dropna=False) == 1])
df = pp.drop_columns(df, log)
print("columns after drop_columns:", df.shape[1])
''')
md("""
**Decision.** `dropna()` on all columns keeps **0 rows** (`warranty_months` is always empty), and even on the technical columns alone it keeps only 340 of 1,824 rows (19 %), so **rows are not dropped for missing values**. No key value is missing. **Columns** are dropped: `warranty_months` is always empty, and `conditioner_type`, `installation_type`, `city` are constant (they carry no information). `raw_specifications` is dropped after its useful numbers are extracted.
""")

md("""
### 5.3 Zero fill

Zero is correct only when it is the true value. Two cases qualify:

* **No heating mode → heating power and heating consumption are 0 W.**
* **Yes/no features not published by the seller → 0 ("not advertised")**, with a `*_missing` indicator so the model can still tell "no" from "not published".

A counter-example: filling the noise level with 0 dB would invent impossibly quiet units and distort the mean.
""")
code('''
noise = df["noise_level_db"]
pd.DataFrame({
    "mean": [noise.mean(), noise.fillna(0).mean(), noise.fillna(noise.mean()).mean()],
    "std": [noise.std(), noise.fillna(0).std(), noise.fillna(noise.mean()).std()],
    "min": [noise.min(), noise.fillna(0).min(), noise.fillna(noise.mean()).min()],
}, index=["observed only", "fillna(0)  (wrong)", "fillna(mean)"]).round(2)
''')
code('''
print("heating power missing:", df["heating_power_w"].isna().sum(),
      "| of these without heating mode:", (df["heating_power_w"].isna() & df["heating_supported"].eq(False)).sum())
print("yes/no gaps:", df[["inverter", "wifi", "dehumidification"]].isna().sum().to_dict())
''')

md("""
### 5.4 Mean, median and group-wise median (slides 12–13)

* **Mean** for a nearly symmetric column with few gaps: noise level (mean 39.1 dB vs median 40 dB).
* **Median** for a skewed column: rating is concentrated at 4.8–5.0, so the median (5.0) is more typical than the mean.
* **Group-wise median** when the value depends on a group: power consumption, heating power, outdoor unit weight and pipe length depend on capacity, so the median of the row's own **capacity band** is used; operating temperatures depend on inverter technology.
""")
code('''
rating = df["rating"]
print(f"rating: mean {rating.mean():.2f}, median {rating.median():.2f}, gaps {rating.isna().sum()}")
consumption = df["cooling_consumption_w"]
band = pp.capacity_band(pp.capacity_from_area(df))
overall, by_band = consumption.median(), consumption.groupby(band, observed=True).median()
pd.DataFrame({"products": band.value_counts().sort_index(), "missing": consumption.isna().groupby(band, observed=True).sum(),
              "group median, W": by_band, "overall median, W": overall}).astype(int)
''')
md("""
The overall median (~1,100 W) would give an 8,000 BTU unit the consumption of a 12,000 BTU unit and a 24,000 BTU unit half of its real consumption. The group-wise median keeps the relation with capacity.
""")

md("""
### 5.5 Default values

* **Mode** for a categorical column with few gaps: energy class (7 gaps) → `"A"` (59 % of products).
* **Explicit category** when a gap is frequent: country of origin (38 % missing) → `"unknown"`, refrigerant → `"unknown"`.
* **Default from another column**: inverter from the product name ("Inverter" → yes, "on/off" → no; precision checked on rows where the specification is known); capacity from room area × the median 343 BTU per m²; cooling power from capacity × 0.293.
""")
code('''
known = df["inverter"].notna()
name = df["name"]
for label, pattern_, value in [("'inverter' in name", pp.INVERTER_IN_NAME, True),
                               ("'on/off' in name", pp.ON_OFF_IN_NAME, False)]:
    hit = known & name.str.contains(pattern_)
    print(f"{label}: {hit.sum()} rows with known spec, precision {(df.loc[hit, 'inverter'] == value).mean():.1%}")
''')

md("### 5.6 Apply every filling rule")
code('''
before_impute = df.copy()
df = pp.impute(df, log)
fill_log = pd.DataFrame([e for e in log if e["step"].startswith(("fill", "default"))])
fill_log
''')
code('''
raw_missing = raw[[c for c in config.ALL_COLUMNS if c != "raw_specifications"]].isna().mean().mul(100)
raw_missing = raw_missing[raw_missing > 0].sort_values()
after_missing = pd.Series({c: df[c].isna().mean() * 100 if c in df else np.nan for c in raw_missing.index})
assert after_missing.fillna(0).eq(0).all()      # every kept column is complete

fig, ax = plt.subplots(figsize=(8, 5))
y = np.arange(len(raw_missing))
dropped = after_missing.isna()
ax.barh(y, raw_missing, height=0.6, color=[UNKNOWN if d else BLUE for d in dropped])
for yi, column in zip(y, raw_missing.index):
    note = "column dropped" if dropped[column] else "filled, now 0 %"
    ax.text(raw_missing[column] + 1, yi, f"{raw_missing[column]:.1f}% → {note}", va="center",
            fontsize=8.5, color=P["text_secondary"])
ax.set_yticks(y, raw_missing.index)
ax.set_xlim(0, 125)
ax.set_xlabel("Missing values in the raw data, % of products")
ax.grid(axis="y", visible=False)
ax.set_title("Plot 17. Missing values in the raw data and what happened to them")
save(fig, "17_missing_before_after")
plt.show()
''')
code('''
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, column, unit in [(axes[0], "cooling_consumption_w", "W"), (axes[1], "noise_level_db", "dB"),
                         (axes[2], "min_operating_temp_c", "°C")]:
    observed = before_impute[column].dropna()
    imputed = df.loc[df[f"{column}_missing"].eq(1), column]
    bins = np.histogram_bin_edges(df[column], bins=30)
    ax.hist([observed, imputed], bins=bins, stacked=True, color=[BLUE, ORANGE],
            label=["observed", "imputed"], edgecolor="white", linewidth=0.5)
    ax.set_title(column)
    ax.set_xlabel(unit)
axes[0].set_ylabel("products")
axes[0].legend()
fig.suptitle("Plot 18. Observed and imputed values (stacked)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "18_imputed_values")
plt.show()
''')
md("""
**Observations**

* Every remaining column is complete; the only dropped column is `warranty_months`.
* Imputed values pile up on a few group medians (orange spikes). This shrinks the variance, which is why every imputed column keeps a `*_missing` indicator: a model can learn that "imputed" rows behave differently.
* Operating temperatures were the most damaged column (half of the published values were setpoint ranges), so they are imputed most often. Treat them as weak features.
""")

# ---------------------------------------------------------------------------
md("""
## 6. Task 3 — Categorical data

| Column | Kind | Values | Encoding |
|---|---|---|---|
| `energy_efficiency_class` | ordinal | D < C < B < A < A+ < A++ < A+++ | explicit map → `energy_class_rank` 1–7 |
| `refrigerant` | nominal, few values (after normalisation) | R32, R410A, other, unknown | one-hot |
| `country_of_origin` | nominal, one dominant value | China 59 %, unknown 38 %, others | grouped to china / other / unknown, one-hot |
| `color` | nominal, 18 spellings | white, black, grey/silver, … | grouped to 4, one-hot |
| `brand` | nominal, **121 values** | long tail | brands with < 20 products → "Other", one-hot; plus frequency `brand_product_count` |
| `capacity_band` | ordered bands of a number | ≤8k … ≥28k BTU | one-hot (lets price change non-linearly with size) |
| yes/no columns | binary | 0 / 1 | already numeric |

### 6.1 Why not 1, 2, 3 (slide 20)
""")
code('''
codes = {name: i for i, name in enumerate(sorted(df["refrigerant"].unique()), start=1)}
print("integer codes:", codes)
print("'mean refrigerant':", round(df["refrigerant"].map(codes).mean(), 2), "<- meaningless")
pd.get_dummies(df["refrigerant"], prefix="refrigerant", dtype=int).head()
''')
md("### 6.2 Ordinal encoding: energy class")
code('''
rank = df["energy_efficiency_class"].astype(str).map(pp.ENERGY_CLASS_RANK)
pd.DataFrame({"products": df["energy_efficiency_class"].value_counts(),
              "rank": pd.Series(pp.ENERGY_CLASS_RANK)}).sort_values("rank")
''')
md("### 6.3 High cardinality: brand")
code('''
counts = df["brand"].value_counts()
for threshold in (5, 10, 20, 50):
    kept = counts[counts >= threshold]
    print(f"brands with >= {threshold:>2} products: {len(kept):>3} brands, cover {kept.sum() / len(df):.0%} of rows")
''')
md("""
With a threshold of 20 the encoding has 22 brand columns + "Other" and still covers ~69 % of products by name. `brand_product_count` (frequency encoding) gives the model one number for every brand, including the rare ones. **Target encoding** (mean price per brand) is not used: computed on all rows, it would leak the price into the features.
""")
md("""
### 6.4 OneHotEncoder fitted on the training part only (slides 22, 26)

`pd.get_dummies` is fine for exploration, but a pipeline must remember the categories it saw during training. Here the split is by collection day, like the lecture's September/October split: the 1,000 products of 2026-11-30 are "train", the 827 of 2026-12-03 are "test".
""")
code('''
cat = df.assign(brand_group=df["brand"].where(df["brand"].map(counts) >= pp.MIN_BRAND_PRODUCTS, "Other"))
train = cat[cat["scraped_date"].astype(str) == "2026-11-30"]
test = cat[cat["scraped_date"].astype(str) != "2026-11-30"]

encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoder.fit(train[["brand_group", "refrigerant", "color_group"]])
X_train_cat = encoder.transform(train[["brand_group", "refrigerant", "color_group"]])
X_test_cat = encoder.transform(test[["brand_group", "refrigerant", "color_group"]])
print("train / test shapes:", X_train_cat.shape, X_test_cat.shape)
print("first columns:", list(encoder.get_feature_names_out()[:6]))

new_rows = pd.DataFrame({"brand_group": ["Gree", "BrandNotSeenBefore"], "refrigerant": ["R32", "R32"],
                         "color_group": ["white", "white"]})
print("unknown brand -> all brand columns 0:", encoder.transform(new_rows)[1, :len(encoder.categories_[0])].sum() == 0)

scaler = StandardScaler().fit(train[["room_area_m2"]])          # fit on train only
print(f"scaler mean from train: {scaler.mean_[0]:.1f} m²; scaled test mean: "
      f"{scaler.transform(test[['room_area_m2']]).mean():.3f} (not exactly 0, as expected)")
''')
md("""
The saved model table is **not scaled**: scaling and the encoder are fitted on the training split in Week 14. The one-hot columns saved below are made with `get_dummies` on the full data only for exploration.
""")

# ---------------------------------------------------------------------------
md("""
## 7. Task 4 — New features from existing ones

| Feature | Formula / source | Why |
|---|---|---|
| `log_price` | ln(price) | target with a nearly symmetric distribution (Week 12) |
| `capacity_kw` | capacity × 0.293 / 1000 | capacity in the unit used in Kazakhstan's shops |
| `btu_per_m2` | capacity / room area | sizing: below ~300 the unit is undersized for its advertised room |
| `eer` | capacity (W) / cooling consumption (W) | energy efficiency ratio, the physical meaning of the energy class |
| `energy_class_rank` | ordinal map of the class | see 6.2 |
| `operating_temp_range_c` | max − min operating temperature | wider range = more capable outdoor unit |
| `low_temp_heating` | heats and works at ≤ −15 °C | relevant for Kazakh winters (heat-pump use) |
| `max_pipe_length_m`, `outdoor_unit_weight_kg` | parsed from `raw_specifications` | weight ~ compressor/heat exchanger size; pipe length ~ installation flexibility |
| `n_specifications`, `n_extra_functions` | number of published features / listed extra modes and functions | richness of the product card and of the feature set |
| `kit_in_name`, `gift_in_name` | regex on the name | bundles: "+ монтажный комплект", or a gift (kettle, microwave, vacuum cleaner, speaker) |
| `log_reviews`, `multi_seller` | ln(1 + reviews), sellers > 1 | popularity on a usable scale |
| `brand_product_count`, `brand_group`, `country_group`, `color_group` | counts / grouping | see section 6 |
| `second_collection_day` | collected on 2026-12-03 | prices of the two collection days may differ |
| `price_outlier` | IQR on log(price) | **not a feature** (from the target) |
""")
code('''
df = pp.add_features(df, log)
df = pp.flag_price_outliers(df, log)
new_features = ["capacity_kw", "btu_per_m2", "eer", "energy_class_rank", "operating_temp_range_c",
                "low_temp_heating", "max_pipe_length_m", "outdoor_unit_weight_kg", "n_specifications",
                "n_extra_functions", "kit_in_name", "gift_in_name", "log_reviews", "multi_seller",
                "brand_product_count", "second_collection_day"]
df[new_features].describe().T.round(2)
''')
code('''
corr = df[new_features].corrwith(df["log_price"], method="spearman").sort_values()
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.barh(corr.index, corr, color=[BLUE if v > 0 else ORANGE for v in corr], height=0.65)
ax.axvline(0, color="#bdbdbd", linewidth=1)
for yi, value in enumerate(corr):
    ax.text(value + (0.01 if value >= 0 else -0.01), yi, f"{value:+.2f}", va="center",
            ha="left" if value >= 0 else "right", fontsize=8.5, color=P["text_secondary"])
ax.set_xlim(-0.5, 0.75)
ax.set_xlabel("Spearman correlation with log(price)")
ax.grid(axis="y", visible=False)
ax.set_title("Plot 19. How the new features relate to price")
save(fig, "19_new_features_vs_price")
plt.show()
''')
code('''
df.groupby("energy_efficiency_class", observed=True).agg(
    products=("eer", "size"), median_eer=("eer", "median"),
    median_price=("price_kzt", "median")).round(2)
''')
md("""
**Observations**

* **Outdoor unit weight** is the strongest new feature (Spearman 0.61, as strong as capacity): heavier units have larger compressors and heat exchangers.
* `eer` (0.29), `low_temp_heating` (0.27), `energy_class_rank` (0.27) and `operating_temp_range_c` (0.22) are positive: efficient, winter-capable units cost more, which matches the inverter premium seen in Week 12.
* `log_reviews` (−0.22), `kit_in_name` (−0.17) and `gift_in_name` (−0.11) are **negative**: the most reviewed products and the bundles are the cheap mass-market segment.
* `btu_per_m2`, `n_extra_functions` and `n_specifications` are close to 0: weak alone, kept for the model stage to judge.
* `eer` grows with the energy class (A ≈ 3.2, A+++ higher), which confirms that the cleaned consumption values make physical sense.
* `capacity_kw` repeats capacity in another unit, so only one of them goes to a model.
""")

# ---------------------------------------------------------------------------
md("""
## 8. Whole pipeline, data contract and saving

`pp.preprocess` runs exactly the steps above. Its output must equal the step-by-step result, pass the data contract (slide 27), and only then is it saved.
""")
code('''
clean, full_log = pp.preprocess(raw)
pd.testing.assert_frame_equal(clean, df)
errors = pp.validate(clean)
if errors:
    raise ValueError("; ".join(errors))
print("contract passed:", len(pp.CONTRACT), "columns checked")

model_ready = pp.encode(clean)
print("clean table:", clean.shape, "| model table:", model_ready.shape,
      "| missing values:", int(model_ready.isna().sum().sum()))
features = model_ready.drop(columns=pp.META_COLUMNS + pp.TARGET_COLUMNS)
assert all(pd.api.types.is_numeric_dtype(t) for t in features.dtypes)
''')
code('''
config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
clean.to_csv(config.CLEAN_CSV_PATH, index=False)
model_ready.to_csv(config.MODEL_READY_CSV_PATH, index=False)
report = {
    "input": str(config.RAW_CSV_PATH.relative_to(PROJECT_ROOT)),
    "rows_in": int(len(raw)), "rows_out": int(len(clean)),
    "clean_columns": int(clean.shape[1]), "model_ready_columns": int(model_ready.shape[1]),
    "model_features": int(features.shape[1]),
    "price_outliers_flagged": int(clean["price_outlier"].sum()),
    "contract_errors": errors,
    "steps": full_log,
}
config.PREPROCESSING_REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
for path in (config.CLEAN_CSV_PATH, config.MODEL_READY_CSV_PATH, config.PREPROCESSING_REPORT_PATH):
    print("saved:", path.relative_to(PROJECT_ROOT))
''')

# ---------------------------------------------------------------------------
md("""
## 9. Conclusions

**Outliers.** Price outliers are found with the IQR rule on log(price) and **flagged**, not removed: they are real premium products. The z-score is weaker on this skewed data. Technical "outliers" were mostly unit mistakes: 43 capacities and ~40 power values were **rescaled**, and impossible values (cooling power that contradicts capacity, setpoint ranges stored as operating temperatures, 5 dB noise) became NaN. Only 3 rows were dropped: 2 cold-room units and 1 listing with contradictory specifications.

**Missing values.** Deleting rows was rejected (gaps depend on the brand; `dropna()` keeps 0 rows, and 19 % even on the technical columns only). Deletion was used for columns: 1 empty and 3 constant. Zero fill was used only where 0 is true (no heating → 0 W) or explicit ("not advertised" yes/no features, with indicators). Mean for noise, median for rating, group-wise median by capacity band or inverter for power, weight, pipe length and temperatures. Defaults: the mode for energy class, "unknown" for country, physical relations for capacity and cooling power, and the product name for inverter. Every filled column has a `*_missing` indicator.

**Categorical data.** Energy class is ordinal (rank 1–7); refrigerant, country, colour, capacity band and brand (22 brands + "Other") are one-hot encoded; `brand_product_count` is a frequency encoding. `OneHotEncoder(handle_unknown="ignore")` and `StandardScaler` were demonstrated with fitting on the training part only.

**New features.** 16 new features; the most useful are outdoor unit weight, EER, low-temperature heating and the bundle flags.

**Output.**

* `data/processed/air_conditioners_clean.csv`: readable clean table (1,824 rows).
* `data/processed/air_conditioners_model_ready.csv`: numeric table with targets `price_kzt` / `log_price` and the features, not scaled.
* `reports/preprocessing_report.json`: every rule and the number of rows it changed.

**Leakage note for Week 14.** Imputation statistics here come from all rows, which is acceptable for a descriptive clean table. For model evaluation the imputers, encoder and scaler will be refitted inside a scikit-learn pipeline on the training split only.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}
out_path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out_path)
print("written", out_path, len(cells), "cells")
