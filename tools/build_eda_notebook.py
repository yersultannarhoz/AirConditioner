"""Build notebooks/02_eda.ipynb (Week 12: exploratory data analysis).

Usage (from the project root, with the venv):
    python tools/build_eda_notebook.py notebooks/02_eda.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/02_eda.ipynb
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
# Week 12 — Exploratory Data Analysis
## Air Conditioner Market Analysis and Price Prediction in Kazakhstan

This notebook explores the dataset collected in Week 11 (`data/raw/air_conditioners_raw.csv`): 1,827 wall-mounted split systems from the Kaspi.kz catalog for Almaty. It describes the data with **Matplotlib** and **Seaborn**, checks its quality, and looks for the factors connected with price.

**Questions**

1. **Data quality.** Which columns are complete, which are missing, and which values look wrong?
2. **Price.** How are prices distributed, and how large is the spread?
3. **Market structure.** Which brands, capacities and energy classes dominate?
4. **Price drivers.** How is price related to cooling capacity, room area, inverter technology, Wi-Fi, brand and energy class?
5. **Popularity.** Are rating, reviews and the number of sellers related to price?

**Rules for this stage.** The raw CSV is not changed. The notebook builds an *analysis view* in memory: it sets data types and adds a few grouping columns (`src/eda.py`). Missing values are not filled and outliers are not removed. Those decisions belong to preprocessing in Week 13 and are listed at the end as recommendations.
""")

md("## 1. Setup")
code('''
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from src import config, eda

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

P = eda.PALETTE
BLUE, ORANGE, AQUA, UNKNOWN = P["blue"], P["orange"], P["aqua"], P["unknown"]
YES_NO_COLORS = {"Yes": BLUE, "No": ORANGE, "Unknown": UNKNOWN}

# One quiet style for every figure: no top/right frame, light horizontal grid,
# text in neutral inks so that colour only marks data.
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

thousands = mticker.FuncFormatter(lambda value, _: f"{value:,.0f}")


def save(fig, name):
    """Save a figure to reports/figures/ and keep it displayed in the notebook."""
    fig.savefig(FIGURES_DIR / f"{name}.png")
    print("saved:", f"reports/figures/{name}.png")


def yes_no(series):
    """Nullable boolean -> 'Yes' / 'No' / 'Unknown' labels for plots."""
    return series.map({True: "Yes", False: "No"}).fillna("Unknown")

print("matplotlib", plt.matplotlib.__version__, "| seaborn", sns.__version__, "| pandas", pd.__version__)
''')

# ---------------------------------------------------------------------------
md("""
## 2. Dataset overview
""")
code('''
df = eda.load_eda_dataset(config.RAW_CSV_PATH)
print(f"{df.shape[0]} rows x {df.shape[1]} columns "
      f"({len(config.ALL_COLUMNS)} raw columns + {df.shape[1] - len(config.ALL_COLUMNS)} analysis columns)")
print("Unique products:", df["product_id"].nunique(), "| brands:", df["brand"].nunique())
print("Collection dates (Almaty):", df["scraped_date"].value_counts().sort_index().to_dict())
df[["name", "brand", "price_kzt", "cooling_capacity_btu", "room_area_m2", "inverter",
    "energy_efficiency_class", "rating", "reviews_count", "sellers_count"]].head()
''')
code('''
numeric_columns = ["price_kzt", "rating_given", "reviews_count", "sellers_count", "cooling_capacity_btu",
                   "room_area_m2", "cooling_power_w", "heating_power_w", "cooling_consumption_w",
                   "heating_consumption_w", "noise_level_db", "min_operating_temp_c", "max_operating_temp_c"]
df[numeric_columns].describe().T.round(1)
''')
code('''
categorical_columns = ["brand", "energy_efficiency_class", "refrigerant", "country_of_origin", "color", "btu_class"]
pd.DataFrame({
    "unique": [df[c].nunique() for c in categorical_columns],
    "most_common": [df[c].mode().iloc[0] for c in categorical_columns],
    "share_of_most_common_%": [round(df[c].value_counts(normalize=True).iloc[0] * 100, 1) for c in categorical_columns],
}, index=categorical_columns)
''')

# ---------------------------------------------------------------------------
md("""
## 3. Data quality

### Plot 1 — Missing values by column (horizontal bar chart)

A horizontal bar chart is used because the column names are long and the bars are easier to compare from a common baseline. Bars are coloured by severity: more than 30 % missing in orange, the rest in blue.
""")
code('''
analysis_columns = [c for c in config.ALL_COLUMNS if c not in ("raw_specifications",)] + ["rating_given"]
missing = eda.missing_summary(df, analysis_columns)
missing = missing[missing["missing"] > 0]

fig, ax = plt.subplots(figsize=(8, 5.5))
colors = [ORANGE if pct > 30 else BLUE for pct in missing["missing_pct"]]
ax.barh(missing.index, missing["missing_pct"], color=colors, height=0.7)
ax.invert_yaxis()
ax.set_xlim(0, 105)
ax.set_xlabel("Missing values, % of products")
ax.set_title("Plot 1. Share of missing values per column")
ax.grid(axis="y", visible=False)
for y, (pct, count) in enumerate(zip(missing["missing_pct"], missing["missing"])):
    ax.text(pct + 1, y, f"{pct:.1f}%  ({count})", va="center", fontsize=8.5, color=P["text_secondary"])
save(fig, "01_missing_values")
plt.show()
missing
''')
md("""
**Observations**

* Product identity, price, rating, reviews, seller count, brand, room area, type and installation method are **complete**.
* `warranty_months` is always empty: Kaspi does not publish warranty for this category (known from Week 11). The column carries no information.
* `rating_given` is missing for about 39 % of products. Kaspi shows a rating of 0 when nobody has rated the product, so 0 means "no rating", not "bad".
* Operating temperatures, country, power consumption, dehumidification and heating power are missing for 27–42 % of products. Sellers simply do not fill these features.
* Missing is not random: it depends on the seller who created the card. This matters for imputation in Week 13.
""")

# ---------------------------------------------------------------------------
md("""
## 4. Univariate analysis

### Plot 2 — Price distribution (histogram + KDE, linear and logarithmic scale)

Two panels show the same variable. On the linear scale the long right tail dominates; on the log scale the shape of the bulk becomes visible. Dashed lines mark the median.
""")
code('''
price = df["price_thousand_kzt"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

sns.histplot(price, bins=60, kde=True, color=BLUE, edgecolor="white", linewidth=0.5, ax=axes[0])
axes[0].set_title("Plot 2a. Price, linear scale")

sns.histplot(price, bins=45, kde=True, log_scale=True, color=BLUE, edgecolor="white", linewidth=0.5, ax=axes[1])
axes[1].set_title("Plot 2b. Price, logarithmic scale")
axes[1].xaxis.set_major_formatter(thousands)
axes[1].xaxis.set_minor_formatter(mticker.NullFormatter())
axes[1].set_xticks([20, 50, 100, 200, 500, 1000, 2000])

for ax in axes:
    ax.axvline(price.median(), color=P["text"], linestyle="--", linewidth=1)
    ax.text(price.median(), ax.get_ylim()[1] * 0.95, f"  median {price.median():,.0f}k",
            fontsize=9, color=P["text"], va="top")
    ax.set_xlabel("Price, thousand KZT")
    ax.set_ylabel("Number of products")
save(fig, "02_price_distribution")
plt.show()

summary = price.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(1)
print(summary.to_string())
print("Skewness:", round(price.skew(), 2), "| skewness of log(price):", round(np.log(price).skew(), 2))
''')
md("""
**Observations**

* Price is strongly **right-skewed**. Most products cost between about 160 and 325 thousand KZT (the interquartile range), while a small group reaches 0.9–2 million KZT.
* On the log scale the distribution is close to symmetric, with **two peaks** at about 170 and 290 thousand KZT. They match the two largest groups of products: small non-inverter units (7–12 thousand BTU) and inverter or larger units (see Plots 7 and 11).
* For a regression model (Week 14), **log(price)** is a better target than price: its skewness is close to zero.
""")

md("""
### Plot 3 — Market structure by capacity and energy class (count plots)

Two count plots on one row: nominal cooling capacity (grouped from the BTU values, see `src/eda.py`) and energy efficiency class, ordered from best to worst. Each bar is labelled with its share.
""")
code('''
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

btu_order = ["7000", "9000", "12000", "18000", "24000", "other", "unknown"]
sns.countplot(data=df, x="btu_class", order=btu_order, color=BLUE, ax=axes[0])
axes[0].patches[-1].set_facecolor(UNKNOWN)  # "unknown" is not a capacity class
axes[0].set_title("Plot 3a. Products by nominal cooling capacity")
axes[0].set_xlabel("Cooling capacity class, BTU/h")

sns.countplot(data=df, x="energy_efficiency_class", order=eda.ENERGY_CLASS_ORDER, color=BLUE, ax=axes[1])
axes[1].set_title("Plot 3b. Products by energy efficiency class")
axes[1].set_xlabel("Energy efficiency class (best → worst)")

for ax in axes:
    ax.set_ylabel("Number of products")
    ax.grid(axis="x", visible=False)
    total = len(df)
    for patch in ax.patches:
        height = patch.get_height()
        ax.annotate(f"{height / total:.0%}", (patch.get_x() + patch.get_width() / 2, height),
                    ha="center", va="bottom", fontsize=8.5, color=P["text_secondary"], xytext=(0, 2),
                    textcoords="offset points")
save(fig, "03_capacity_and_energy_class")
plt.show()
''')
md("""
**Observations**

* The market is concentrated in **9,000 and 12,000 BTU** units (rooms of about 25–35 m²), followed by 18,000 and 24,000 BTU.
* About 18 % of products have a capacity that is either missing (grey bar) or outside the nominal classes ("other").
* Class **A** dominates (59 %). A+, A++ and A+++ together make up about 39 %. Classes B–D are rare (about 2 %), so energy class mostly separates "A" from "better than A".
""")

md("""
### Plot 4 — Share of products with each feature (100 % stacked horizontal bars)

Each bar splits all products into *Yes*, *No* and *Unknown* (not published). Showing "Unknown" explicitly avoids a misleading picture: a missing feature is not the same as "No".
""")
code('''
features = {"inverter": "Inverter compressor", "wifi": "Wi-Fi / smartphone control",
            "dehumidification": "Dehumidification mode", "installation_kit": "Installation kit included",
            "heating_supported": "Heating mode"}
shares = pd.DataFrame({label: yes_no(df[column]).value_counts(normalize=True) * 100
                       for column, label in features.items()}).T.reindex(columns=["Yes", "No", "Unknown"]).fillna(0)
shares = shares.sort_values("Yes")

fig, ax = plt.subplots(figsize=(9, 3.6))
left = np.zeros(len(shares))
for answer in ["Yes", "No", "Unknown"]:
    values = shares[answer].to_numpy()
    ax.barh(shares.index, values, left=left, color=YES_NO_COLORS[answer], label=answer,
            height=0.62, edgecolor="white", linewidth=2)
    for y, (start, width) in enumerate(zip(left, values)):
        if width >= 6:
            ax.text(start + width / 2, y, f"{width:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if answer != "Unknown" else P["text"])
    left += values
ax.set_xlim(0, 100)
ax.set_xlabel("Share of products, %")
ax.set_title("Plot 4. Feature availability across all products")
ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
ax.grid(False)
save(fig, "04_feature_shares")
plt.show()
shares.round(1)
''')
md("""
**Observations**

* Almost every product supports **heating** (it is a heat pump), so this feature cannot explain price differences.
* Only about 38 % of products are confirmed **inverter** models. 16 % do not publish the feature at all.
* The installation kit is included for about half of the products. This matters for price comparisons because the kit is part of the price.
""")

md("""
### Plot 5 — Brands: number of products and median price (two aligned bar charts)

The two measures have different units, so they are drawn in **two panels sharing the brand axis** instead of one chart with two y-axes. Brands are sorted by the number of products.
""")
code('''
top_brands = df["brand"].value_counts().nlargest(15).index
brand_stats = (df[df["brand"].isin(top_brands)].groupby("brand")
               .agg(products=("product_id", "size"), median_price=("price_thousand_kzt", "median"))
               .sort_values("products", ascending=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
axes[0].barh(brand_stats.index, brand_stats["products"], color=BLUE, height=0.7)
axes[0].set_title("Plot 5a. Number of products (15 largest brands)")
axes[0].set_xlabel("Products")
axes[1].barh(brand_stats.index, brand_stats["median_price"], color=AQUA, height=0.7)
axes[1].axvline(df["price_thousand_kzt"].median(), color=P["text"], linestyle="--", linewidth=1)
axes[1].set_title("Plot 5b. Median price, thousand KZT")
axes[1].set_xlabel(f"Median price, thousand KZT (dashed line: overall median {df['price_thousand_kzt'].median():,.0f})")
axes[0].invert_yaxis()
for ax, column, fmt in [(axes[0], "products", "{:.0f}"), (axes[1], "median_price", "{:.0f}")]:
    ax.grid(axis="y", visible=False)
    for y, value in enumerate(brand_stats[column]):
        ax.text(value, y, " " + fmt.format(value), va="center", fontsize=8.5, color=P["text_secondary"])
save(fig, "05_brands_count_and_price")
plt.show()
print("Share of products from the 10 largest brands:",
      f"{(df['brand_top10'] != 'Other').mean():.0%}", "| brands with one product:",
      (df["brand"].value_counts() == 1).sum())
''')
md("""
**Observations**

* The market is **fragmented**: 121 brands, and the 10 largest brands cover only about half of the products. 17 brands have a single product.
* Gree, ALMACOM and Midea have the most products.
* Median prices differ by a factor of more than 2 between brands: from 150 thousand KZT (SNOWCAP) to 360 thousand (CENTEK). Budget brands (SNOWCAP, Hausberg, TCL, ALMACOM, MDV) sit below the overall median. CENTEK, LG, Samsung and Gree sit well above it.
* Brand is a candidate price driver, but brands also differ in capacity mix: a brand that sells mostly large units has a high median for that reason alone. A model has to separate the two effects.
""")

# ---------------------------------------------------------------------------
md("""
## 5. Bivariate analysis: what is related to price?

### Plot 6 — Price by brand (box plots)

Box plots show median, quartiles and outliers for the 10 largest brands plus "Other", ordered by median price. The log scale keeps the expensive outliers from flattening the boxes.
""")
code('''
order = df.groupby("brand_top10")["price_thousand_kzt"].median().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(10, 5.5))
sns.boxplot(data=df, y="brand_top10", x="price_thousand_kzt", order=order, color="#b6d5f8",
            width=0.6, linewidth=1, fliersize=3,
            flierprops={"marker": "o", "markerfacecolor": BLUE, "markeredgecolor": "white", "alpha": 0.7},
            medianprops={"color": P["blue_ramp"][6], "linewidth": 2}, ax=ax)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(thousands)
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000])
ax.set_xlabel("Price, thousand KZT (log scale)")
ax.set_ylabel("")
ax.set_title("Plot 6. Price distribution by brand (10 largest + Other)")
save(fig, "06_price_by_brand_boxplot")
plt.show()
''')
md("""
**Observations**

* Price ranges of brands **overlap strongly**: every large brand covers budget and premium segments, depending on capacity.
* The most extreme prices are in "Other": premium brands outside the top 10 (Daikin, LG Artcool), a cold-room unit (Polair) and a few suspicious listings (section 7).
* Several brands show outliers far above their box. They are checked in section 7.
""")

md("""
### Plot 7 — Price by capacity class, split by inverter (split violin plot)

A split violin plot compares the full price distribution of inverter (left half) and non-inverter (right half) models inside each nominal capacity class. Products with unknown inverter status are left out of this plot.
""")
code('''
subset = df[df["btu_class"].isin(["7000", "9000", "12000", "18000", "24000"]) & df["inverter"].notna()].copy()
subset["Inverter"] = yes_no(subset["inverter"])
fig, ax = plt.subplots(figsize=(11, 5))
sns.violinplot(data=subset, x="btu_class", y="price_thousand_kzt", hue="Inverter", hue_order=["Yes", "No"],
               order=["7000", "9000", "12000", "18000", "24000"], split=True, inner="quart",
               palette={"Yes": BLUE, "No": ORANGE}, cut=0, density_norm="width", linewidth=0.8, ax=ax)
ax.set_ylim(0, 1000)
ax.set_xlabel("Cooling capacity class, BTU/h")
ax.set_ylabel("Price, thousand KZT")
ax.set_title("Plot 7. Price by capacity class: inverter vs non-inverter")
ax.legend(title="Inverter", loc="upper left")
save(fig, "07_price_by_capacity_inverter_violin")
plt.show()

premium = (subset.groupby(["btu_class", "Inverter"])["price_thousand_kzt"].median().unstack()
           .reindex(["7000", "9000", "12000", "18000", "24000"]))
premium["inverter_premium_%"] = ((premium["Yes"] / premium["No"] - 1) * 100).round(0)
print("Products above 1 million KZT not shown:", int((subset["price_thousand_kzt"] > 1000).sum()))
premium.round(0)
''')
md("""
**Observations**

* Price rises step by step with capacity: each capacity class sits on a higher level than the previous one.
* Inside every capacity class, **inverter models are more expensive** than non-inverter models; the median premium is shown in the table above.
* The distributions get wider with capacity: large units have a bigger premium segment.
""")

md("""
### Plot 8 — Cooling capacity vs price (scatter plot)

Each point is one product, coloured by inverter status (3 categories). The y-axis uses a log scale. Products with capacities over 40,000 BTU are outside the visible range.
""")
code('''
plot_df = df.assign(Inverter=yes_no(df["inverter"]))
fig, ax = plt.subplots(figsize=(10, 5.5))
sns.scatterplot(data=plot_df, x="cooling_capacity_btu", y="price_thousand_kzt", hue="Inverter",
                hue_order=["Yes", "No", "Unknown"], palette=YES_NO_COLORS, s=22, alpha=0.65,
                edgecolor="white", linewidth=0.4, ax=ax)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(thousands)
ax.yaxis.set_minor_formatter(mticker.NullFormatter())
ax.set_yticks([20, 50, 100, 200, 500, 1000, 2000])
ax.set_xlim(0, 40000)
ax.xaxis.set_major_formatter(thousands)
ax.set_xlabel("Cooling capacity, BTU/h")
ax.set_ylabel("Price, thousand KZT (log scale)")
ax.set_title("Plot 8. Cooling capacity and price")
ax.legend(title="Inverter", loc="lower right")
save(fig, "08_capacity_vs_price_scatter")
plt.show()
valid = df[["cooling_capacity_btu", "price_kzt"]].dropna()
print("Spearman correlation (capacity, price):", round(valid.corr(method="spearman").iloc[0, 1], 2),
      "| products with capacity > 40,000 BTU (not shown):", int((df["cooling_capacity_btu"] > 40000).sum()))
''')
md("""
**Observations**

* Capacity takes a few **discrete values** (vertical stripes at 7, 9, 12, 18 and 24 thousand BTU). Inside each stripe price varies a lot: for 12,000 BTU, the 5th and 95th percentiles are about 130 and 490 thousand KZT.
* A few points sit at almost zero capacity. The seller entered the capacity in thousands (e.g. "12" instead of 12,000). These are entry errors (section 7).
* The relationship is monotonic but not linear: price grows more slowly than capacity. A log transform or capacity classes will suit a model better than raw BTU.
* Blue (inverter) points lie mostly above orange (non-inverter) points in each stripe, consistent with Plot 7.
""")

md("""
### Plot 9 — Room area vs price with a regression line (regression plot)

`regplot` draws a linear fit of log(price) on room area with a 95 % confidence band. Points are jittered slightly because many areas are round numbers.
""")
code('''
reg_df = df[(df["room_area_m2"] <= 100)].assign(log10_price=lambda d: np.log10(d["price_kzt"]))
fig, ax = plt.subplots(figsize=(9, 5))
sns.regplot(data=reg_df, x="room_area_m2", y="log10_price", x_jitter=0.6, ci=95,
            scatter_kws={"s": 14, "alpha": 0.35, "color": BLUE, "edgecolor": "none"},
            line_kws={"color": ORANGE, "linewidth": 2}, ax=ax)
ticks = [20, 50, 100, 200, 500, 1000, 2000]
ax.set_yticks(np.log10(np.array(ticks) * 1000))
ax.set_yticklabels([f"{t:,}" for t in ticks])
ax.set_xlabel("Recommended room area, m²")
ax.set_ylabel("Price, thousand KZT (log scale)")
ax.set_title("Plot 9. Room area and price, linear fit on log(price)")
save(fig, "09_room_area_vs_price_regplot")
plt.show()
slope, intercept = np.polyfit(reg_df["room_area_m2"], reg_df["log10_price"], 1)
print(f"Each extra 10 m² is associated with about {(10 ** (slope * 10) - 1) * 100:.0f}% higher price "
      f"(simple fit, no other variables) | Pearson r = {reg_df[['room_area_m2', 'log10_price']].corr().iloc[0, 1]:.2f}")
''')
md("""
**Observations**

* Room area is **complete** (no missing values) and strongly related to price. The simple fit gives a roughly constant percentage increase in price per extra square metre.
* Room area and capacity carry almost the same information (see the correlation heatmap below). A model should use one of them, or both with care.
""")

md("""
### Plot 10 — Price distribution with and without Wi-Fi (ECDF)

An empirical cumulative distribution function (ECDF) shows, for every price, which share of products costs less. Curves further to the right mean higher prices. Unlike a histogram, no bin size has to be chosen.
""")
code('''
wifi_df = df.assign(WiFi=yes_no(df["wifi"]))
fig, ax = plt.subplots(figsize=(9, 4.8))
sns.ecdfplot(data=wifi_df, x="price_thousand_kzt", hue="WiFi", hue_order=["Yes", "No", "Unknown"],
             palette=YES_NO_COLORS, linewidth=2, log_scale=True, ax=ax)
ax.axhline(0.5, color=P["text_secondary"], linestyle=":", linewidth=1)
ax.xaxis.set_major_formatter(thousands)
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000])
ax.set_xlabel("Price, thousand KZT (log scale)")
ax.set_ylabel("Share of products at or below this price")
ax.set_title("Plot 10. Cumulative price distribution by Wi-Fi support")
sns.move_legend(ax, "lower right", title="Wi-Fi")
save(fig, "10_price_ecdf_by_wifi")
plt.show()
wifi_df.groupby("WiFi")["price_thousand_kzt"].describe()[["count", "25%", "50%", "75%"]].round(0)
''')
md("""
**Observations**

* The Wi-Fi curve lies to the **right** of the no-Wi-Fi curve over almost the whole range: products with Wi-Fi are more expensive at every quantile.
* Part of this difference comes from the fact that Wi-Fi is more common on inverter and premium models. The effect of Wi-Fi alone has to be estimated by a model with several variables.
""")

md("""
### Plot 11 — Median price by capacity class (line plot with interquartile band)

A line plot connects the median price of each capacity class, separately for inverter and non-inverter models. The shaded band is the interquartile range (25th–75th percentile).
""")
code('''
line_df = subset.copy()
line_df["btu_class_num"] = line_df["btu_class"].astype(int) / 1000
fig, ax = plt.subplots(figsize=(9, 4.8))
sns.lineplot(data=line_df, x="btu_class_num", y="price_thousand_kzt", hue="Inverter", hue_order=["Yes", "No"],
             palette={"Yes": BLUE, "No": ORANGE}, estimator="median", errorbar=("pi", 50),
             marker="o", markersize=8, linewidth=2, err_kws={"alpha": 0.15}, ax=ax)
ax.set_xticks([7, 9, 12, 18, 24])
ax.set_xlabel("Cooling capacity class, thousand BTU/h")
ax.set_ylabel("Price, thousand KZT")
ax.set_title("Plot 11. Median price and interquartile range by capacity")
medians = line_df.groupby(["Inverter", "btu_class_num"])["price_thousand_kzt"].median()
for answer, color in [("Yes", BLUE), ("No", ORANGE)]:
    last = medians.loc[answer].iloc[-1]
    ax.annotate(f"{'Inverter' if answer == 'Yes' else 'Non-inverter'}: {last:,.0f}k", (24, last),
                xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=P["text"])
ax.set_xlim(6, 29)
ax.legend(title="Inverter", loc="upper left")
save(fig, "11_median_price_by_capacity_line")
plt.show()
''')
md("""
**Observations**

* Median price increases almost **linearly with capacity** for both groups.
* The gap between the medians is about 26 thousand KZT at 7,000 BTU and 64–76 thousand from 9,000 BTU upward. In relative terms the premium is largest for 9,000–12,000 BTU units (about 45 %).
""")

md("""
### Plot 12 — Price by number of sellers (boxen plot)

RQ4 asks whether popularity is related to price. The number of sellers is grouped into four bins. A boxen (letter-value) plot shows more quantiles than a box plot, which suits groups of different sizes.
""")
code('''
seller_bins = pd.cut(df["sellers_count"], bins=[0, 1, 3, 7, 100], labels=["1", "2–3", "4–7", "8+"])
fig, ax = plt.subplots(figsize=(9, 4.8))
counts = seller_bins.value_counts().reindex(["1", "2–3", "4–7", "8+"])
sns.boxenplot(x=seller_bins, y=df["price_thousand_kzt"], color=BLUE, linewidth=0.6,
              flier_kws={"s": 6, "alpha": 0.5}, ax=ax)
ax.set_xticks(range(4), [f"{label}\\n(n = {n})" for label, n in counts.items()])
ax.set_yscale("log")
ax.yaxis.set_major_formatter(thousands)
ax.yaxis.set_minor_formatter(mticker.NullFormatter())
ax.set_yticks([20, 50, 100, 200, 500, 1000, 2000])
ax.set_xlabel("Number of sellers in Almaty")
ax.set_ylabel("Price, thousand KZT (log scale)")
ax.set_title("Plot 12. Price by number of sellers")
save(fig, "12_price_by_sellers_boxen")
plt.show()
df.groupby(seller_bins, observed=True)[["price_thousand_kzt", "reviews_count"]].median().round(0)
''')
md("""
**Observations**

* Products with a **single seller are the most expensive** group (median about 251 thousand KZT vs about 220 thousand with 2 or more sellers) and have the widest spread. This group contains rare premium units and unpopular products.
* Beyond two sellers, the median price **does not fall further**; only the spread narrows. The relationship is weak overall (Spearman −0.10).
* Products with more sellers have many more reviews (median 0 reviews with one seller, 13 with 8 or more): sellers concentrate on popular models.
""")

# ---------------------------------------------------------------------------
md("""
## 6. Multivariate analysis

### Plot 13 — Correlation matrix (heatmap)

Spearman rank correlation is used because most variables are skewed and the relationships are monotonic rather than linear. Only the lower triangle is shown. Blue means negative, red means positive, grey means no relationship.
""")
code('''
corr_columns = {"price_kzt": "Price", "cooling_capacity_btu": "Capacity BTU", "room_area_m2": "Room area",
                "cooling_power_w": "Cooling power", "cooling_consumption_w": "Cooling consumption",
                "noise_level_db": "Noise", "rating_given": "Rating", "reviews_count": "Reviews",
                "sellers_count": "Sellers", "inverter": "Inverter", "wifi": "Wi-Fi",
                "installation_kit": "Installation kit"}
corr_df = df[list(corr_columns)].astype("float").rename(columns=corr_columns)
corr = corr_df.corr(method="spearman")
# Lower triangle without the empty first row and last column.
corr_plot = corr.iloc[1:, :-1]
mask = np.triu(np.ones_like(corr_plot, dtype=bool), k=1)
cmap = LinearSegmentedColormap.from_list("blue_grey_red", P["diverging"])

fig, ax = plt.subplots(figsize=(9.5, 7.5))
sns.heatmap(corr_plot, mask=mask, cmap=cmap, vmin=-1, vmax=1, center=0, annot=True, fmt=".2f",
            annot_kws={"size": 8}, linewidths=1.5, linecolor="white", square=True,
            cbar_kws={"shrink": 0.7, "label": "Spearman correlation"}, ax=ax)
ax.set_title("Plot 13. Spearman correlation between numeric and yes/no variables")
ax.grid(False)
save(fig, "13_correlation_heatmap")
plt.show()
corr["Price"].drop("Price").sort_values(key=abs, ascending=False).round(2).to_frame("correlation with price")
''')
md("""
**Observations**

* Price is most strongly related to **room area (0.61), capacity (0.52) and power consumption (0.46)**. Room area is strongly correlated with capacity (0.85) and consumption (0.80): they all describe the size of the unit (multicollinearity). Cooling power correlates less (0.49 with capacity) because of the unit errors found in section 7.
* **Inverter (0.39) and Wi-Fi (0.34)** have a moderate positive relationship with price, and with each other (0.42): premium models tend to have both.
* **Noise** rises with size (0.35–0.39), so it is related to price mainly through size.
* Reviews have a weak negative relationship with price (−0.22) and a moderate positive one with sellers (0.39): cheaper mass-market models are bought and reviewed more.
* Rating is almost unrelated to price (0.15).
""")

md("""
### Plot 14 — Pairwise relationships (pair plot)

A pair plot shows scatter plots of every pair of key numeric variables and their distributions on the diagonal, coloured by inverter status. Prices and reviews are on a log scale to make the patterns visible.
""")
code('''
pair_df = df.assign(
    **{"log10 price": np.log10(df["price_kzt"]),
       "log10 (reviews+1)": np.log10(df["reviews_count"] + 1),
       "Inverter": yes_no(df["inverter"])}
).rename(columns={"room_area_m2": "room area m²", "noise_level_db": "noise dB"})
pair_df = pair_df[pair_df["Inverter"] != "Unknown"]
grid = sns.pairplot(pair_df, vars=["log10 price", "room area m²", "noise dB", "log10 (reviews+1)"],
                    hue="Inverter", hue_order=["Yes", "No"], palette={"Yes": BLUE, "No": ORANGE},
                    corner=True, height=2.2, diag_kind="kde",
                    plot_kws={"s": 10, "alpha": 0.45, "edgecolor": "none"})
grid.figure.suptitle("Plot 14. Pairwise relationships of key variables", x=0.02, ha="left",
                     fontweight="bold", y=1.02)
save(grid.figure, "14_pairplot")
plt.show()
''')
md("""
**Observations**

* The diagonal confirms the shape of each variable: log(price) is roughly symmetric; reviews are concentrated at zero.
* Room area is the clearest single driver of log(price).
* Noise rises slightly with price and room area, but the cloud is wide: noise is not a separate price driver.
""")

# ---------------------------------------------------------------------------
md("""
## 7. Outliers and suspicious values

The EDA does not remove anything; it lists the issues for preprocessing in Week 13. The IQR rule (1.5 × IQR beyond the quartiles) is applied to log(price), and simple plausibility limits are applied to technical columns.
""")
code('''
log_price_outlier = eda.iqr_outliers(np.log10(df["price_kzt"]))
checks = {
    "price outlier (IQR on log price)": log_price_outlier,
    "capacity > 40,000 BTU": df["cooling_capacity_btu"] > 40000,
    "capacity < 5,000 BTU (entered in thousands)": df["cooling_capacity_btu"] < 5000,
    "cooling power > 20,000 W": df["cooling_power_w"] > 20000,
    "cooling power < 500 W": df["cooling_power_w"] < 500,
    "noise < 15 dB": df["noise_level_db"] < 15,
    "max operating temp > 60 °C": df["max_operating_temp_c"] > 60,
    "max operating temp < 0 °C": df["max_operating_temp_c"] < 0,
    "cold-room refrigeration unit (Polair)": df["brand"].eq("Polair"),
    "rating 0 = not rated": df["rating"] == 0,
}
pd.DataFrame({"products": {name: int(mask.sum()) for name, mask in checks.items()}})
''')
code('''
cols = ["name", "brand", "price_kzt", "cooling_capacity_btu", "room_area_m2", "sellers_count"]
print("Cheapest and most expensive price outliers:")
pd.concat([df[log_price_outlier].nsmallest(3, "price_kzt"), df[log_price_outlier].nlargest(5, "price_kzt")])[cols]
''')
code('''
print("Cold-room refrigeration units that passed the Week 11 scope filter:")
display(df[df["brand"].eq("Polair")][["name", "price_kzt", "refrigerant", "min_operating_temp_c",
                                      "max_operating_temp_c", "room_area_m2"]])
print("Refrigerant values as published (inconsistent spelling of the same gas):")
df["refrigerant"].value_counts(dropna=False).to_frame("products")
''')
md("""
**Observations**

* **Price outliers** exist on both sides. The low side includes a no-name "CX-141" at 14,999 KZT whose specifications (7,000 BTU for 50 m²) do not match. The high side is mainly premium brands and 24,000+ BTU units, which are real products, not errors.
* **Out-of-scope products:** two **Polair** units are refrigeration equipment for cold rooms (one works at −25…−15 °C), not air conditioners. They passed the Week 11 filter because one uses R 407 instead of R 404A and the other does not publish its refrigerant. They should be removed in Week 13.
* **Technical entry errors:** capacity entered in thousands (5 products below 5,000 BTU), cooling power entered in kW (38 products below 500 W) or in BTU (9 above 20,000 W). These are typing mistakes by sellers.
* **Negative maximum temperature:** for a few products the seller gave only the heating limit ("обогрев до −15 °C"), which the Week 11 parser stored as the maximum.
* **Refrigerant spelling** is inconsistent ("R 410A" and "R 410" are the same gas; "R136a" is probably R134a). This needs normalisation.
* **Rating 0** means "not rated"; it must not be used as a real rating.
""")

# ---------------------------------------------------------------------------
md("""
## 8. Conclusions

**Data quality**

* 1,827 unique products. Price, brand, room area, rating, reviews and sellers are complete. Technical features are missing for 1–42 % of products, depending on the column; `warranty_months` is always empty.
* Missing values depend on the seller who filled the product card, so they are not missing at random.

**Main findings**

1. **Price is right-skewed**; log(price) is close to symmetric and is the better modelling target.
2. **Size drives price.** Room area, capacity and cooling power are the strongest correlates of price and are strongly correlated with each other.
3. **Inverter and Wi-Fi add a premium** inside each capacity class.
4. **Brand matters, but ranges overlap.** The market is fragmented (121 brands); premium brands are mostly in the long tail.
5. **Popularity is weakly related to price.** Single-seller products are the most expensive group; popular products have more sellers and reviews. Rating is almost unrelated to price.
6. Energy class is dominated by "A"; few products have B–D.

**Recommendations for Week 13 (preprocessing)**

| Issue | Proposed handling |
|---|---|
| 2 Polair cold-room units in the data | remove (out of scope) |
| `warranty_months` always empty | drop the column |
| Rating 0 means "not rated" | convert 0 to missing, add a `has_rating` flag |
| Skewed price | model `log(price)` |
| Capacity as many raw values | use capacity classes or log(capacity); room area as an alternative |
| Impossible technical values (capacity in thousands, power in kW or BTU) | rescale when the unit is clear, otherwise set to missing |
| Negative maximum temperature | set to missing |
| Refrigerant spelling | normalise to R32 / R410A / other |
| Missing yes/no features | keep "unknown" as its own category instead of guessing "No" |
| Collinear size variables | keep one of room area / capacity / power for linear models |
| Rare brands | group brands with few products into "Other" |

All figures are saved in `reports/figures/`.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}
out_path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out_path)
print("written", out_path, len(cells), "cells")
