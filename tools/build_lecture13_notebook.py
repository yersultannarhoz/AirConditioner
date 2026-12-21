"""Build notebooks/lecture13_exercises.ipynb (Lecture 13 code, Exercises 1-2, self-check answers).

Usage (from the project root, with the venv):
    python tools/build_lecture13_notebook.py notebooks/lecture13_exercises.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/lecture13_exercises.ipynb
"""
import sys
from pathlib import Path

import nbformat as nbf

out_path = Path(sys.argv[1])
cells = []
md = lambda text: cells.append(nbf.v4.new_markdown_cell(text.strip()))
code = lambda text: cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
# Lecture 13 — Data Preprocessing: lecture code and exercises

This notebook runs the code of Lecture 13 (slides 6–29) on a small synthetic orders table, solves the two in-class exercises (slides 30–31), and answers the self-check questions (slide 33). The same techniques are applied to the Kaspi dataset in `03_preprocessing.ipynb`.
""")
code('''
from io import StringIO

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

pd.set_option("display.width", 160)
''')

# ---------------------------------------------------------------------------
md("""
## Part 1. Profiling and data quality (slides 6–8)

A raw "delivery export" with the typical problems: a duplicate order, a text amount, a dash for missing, inconsistent city spelling, a future date and an extreme amount.
""")
code('''
RAW_CSV = """order_id,city,channel,amount_kzt,order_date,loaded_at
1,Almaty,app,12500,2026-09-01,2026-09-02 10:00
2,almaty ,web,-,2026-09-02,2026-09-03 10:00
3,Astana,app,11 000,2026-09-03,2026-09-04 10:00
4,Nur-Sultan,web,,03.09.2026,2026-09-04 10:00
5,Shymkent,app,950000,2026-09-05,2026-09-06 10:00
5,Shymkent,app,9500,2026-09-05,2026-09-07 10:00
6,Astana,app,15000,2026-09-06,2026-09-07 10:00
7,Almaty,web,9800,2030-01-01,2026-09-08 10:00
"""
raw = pd.read_csv(StringIO(RAW_CSV))
print(raw.shape)
print(raw.dtypes)        # amount_kzt is object (str): text in a numeric column
raw.info()
''')
code('''
amount = pd.to_numeric(raw["amount_kzt"].str.replace(" ", ""), errors="coerce")
dates = pd.to_datetime(raw["order_date"], format="%Y-%m-%d", errors="coerce")
run_date = pd.Timestamp("2026-09-10")
quality = pd.Series({
    "completeness": amount.notna().mean(),
    "validity": (amount > 0).mean(),
    "uniqueness": 1 - raw["order_id"].duplicated().mean(),
    "consistency": raw["city"].isin(["Almaty", "Astana", "Shymkent"]).mean(),
    "timeliness": (dates <= run_date).mean(),
})
(quality * 100).round(1).to_frame("score, %")     # slide 7: each dimension = share of rows passing a rule
''')

# ---------------------------------------------------------------------------
md("## Part 2. Missing values (slides 10–13)")
code('''
orders = pd.read_csv(StringIO(RAW_CSV), na_values=["-"])      # declare placeholders when reading
orders["amount_kzt"] = pd.to_numeric(orders["amount_kzt"].str.replace(" ", ""), errors="coerce")
print(orders.isna().sum())

s = pd.Series([5, -1, 7, 999])                                   # sentinel numbers
print(s.replace([-1, 999], np.nan).tolist())
print(pd.Series([1, None, 3]).dtype, "->", pd.Series([1, None, 3]).astype("Int64").dtype)
''')
code('''
missing = orders["amount_kzt"].isna()                            # slide 11: is the gap random?
missing.groupby(orders["channel"]).mean()
''')
code('''
amounts = pd.Series([9800, 12500, 11000, 15000, 950000])         # slide 13: mean vs median
print("mean:", amounts.mean(), "| median:", amounts.median())

orders["city"] = orders["city"].str.strip().str.lower().replace({"nur-sultan": "astana"}).str.title()
orders["amount_missing"] = orders["amount_kzt"].isna().astype(int)   # indicator first
med = orders.groupby("city")["amount_kzt"].transform("median")
orders["amount_kzt"] = orders["amount_kzt"].fillna(med)
orders[["order_id", "city", "amount_kzt", "amount_missing"]]
''')

# ---------------------------------------------------------------------------
md("## Part 3. Duplicates, types, outliers (slides 15–18)")
code('''
print("exact duplicates:", orders.duplicated().sum())
print("key duplicates:", orders.duplicated("order_id").sum())
latest = (orders.sort_values("loaded_at")
                .drop_duplicates("order_id", keep="last"))      # never keep='last' without sorting
print(len(orders), "->", len(latest))
''')
code('''
s = raw["order_date"]
iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")      # one format at a time
dot = pd.to_datetime(s, format="%d.%m.%Y", errors="coerce")
iso.fillna(dot).dt.date.tolist()
''')
code('''
values = pd.Series([12000] * 9 + [950000], dtype=float)          # slide 17: n=10
z = (values - values.mean()) / values.std()
q1, q3 = values.quantile([0.25, 0.75])
high = q3 + 1.5 * (q3 - q1)
print(f"max |z| = {z.abs().max():.2f} (< 3, z-score misses it); IQR upper fence = {high:,.0f} -> flagged:",
      int((values > high).sum()))
print("theoretical max |z| for n=10:", round((10 - 1) / np.sqrt(10), 2))
''')
code('''
low = q1 - 1.5 * (q3 - q1)                                        # slide 18: drop, cap, flag
pd.DataFrame({
    "original": values,
    "cap": values.clip(low, high),
    "flag": values > high,
}).tail(3).assign(drop_keeps_row=lambda d: ~d["flag"])
''')

# ---------------------------------------------------------------------------
md("## Part 4. Encoding and scaling (slides 20–23)")
code('''
codes = {"Almaty": 1, "Astana": 2, "Shymkent": 3}
print("'mean city' with integer codes:", round(latest["city"].map(codes).mean(), 2), "<- meaningless")
pd.get_dummies(latest, columns=["city"], dtype=int).filter(like="city_")
''')
code('''
tier_order = {"economy": 1, "standard": 2, "express": 3}           # ordered categories: map explicitly
print(pd.Series(["express", "economy", "standard"]).map(tier_order).tolist())

enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
enc.fit(latest[["city"]])
print(enc.get_feature_names_out())
new = pd.DataFrame({"city": ["Astana", "Aktobe"]})
print(enc.transform(new))                                          # unseen Aktobe -> all zeros
''')
code('''
x = latest[["amount_kzt"]]
pd.DataFrame({
    "amount": x["amount_kzt"].values,
    "standard": StandardScaler().fit_transform(x).ravel().round(2),
    "minmax": MinMaxScaler().fit_transform(x).ravel().round(3),   # one extreme squeezes the rest to ~0
})
''')

# ---------------------------------------------------------------------------
md("## Part 5. Leakage and a data contract (slides 25–27)")
code('''
CONTRACT = {
    "order_id": {"unique": True},
    "city": {"allowed": {"Almaty", "Astana", "Shymkent"}},
    "amount_kzt": {"min": 0, "max": 5_000_000},
}


def validate(df, contract):
    """Return every problem at once instead of stopping at the first one."""
    errors = []
    for col, rules in contract.items():
        if rules.get("unique") and df[col].duplicated().any():
            errors.append(f"{col}: duplicates")
        if "allowed" in rules and not df[col].isin(rules["allowed"]).all():
            errors.append(f"{col}: values outside {sorted(rules['allowed'])}")
        if "min" in rules and (df[col] < rules["min"]).any():
            errors.append(f"{col}: below {rules['min']}")
        if "max" in rules and (df[col] > rules["max"]).any():
            errors.append(f"{col}: above {rules['max']}")
    return errors


print("raw orders:", validate(orders, CONTRACT))
print("cleaned orders:", validate(latest, CONTRACT))
''')

# ---------------------------------------------------------------------------
md("""
## Exercise 1. Profile and impute a CSV (slide 30)

1. Read the CSV with `na_values` for `'-'` and `'?'`; print missing % per column.
2. Fill `age` with the city median plus an `age_missing` indicator; fill `channel` with the mode.
3. Keep the latest row per `order_id` (sort by `loaded_at`) and print the number of rows removed.
""")
code('''
EX1_CSV = """order_id,city,channel,age,loaded_at
101,Almaty,app,34,2026-09-01 09:00
102,Astana,web,39,2026-09-01 09:05
103,Almaty,-,28,2026-09-01 09:10
104,Shymkent,app,45,2026-09-01 09:15
102,Astana,web,41,2026-09-02 08:00
105,Astana,app,-,2026-09-02 08:30
106,Almaty,web,?,2026-09-02 09:00
109,Astana,app,?,2026-09-03 12:00
107,Shymkent,-,52,2026-09-02 09:30
104,Shymkent,app,46,2026-09-03 10:00
108,Almaty,app,31,2026-09-03 11:00
"""
ex1 = pd.read_csv(StringIO(EX1_CSV), na_values=["-", "?"])
print((ex1.isna().mean() * 100).round(1).to_string())
''')
code('''
ex1["age_missing"] = ex1["age"].isna().astype(int)
ex1["age"] = ex1["age"].fillna(ex1.groupby("city")["age"].transform("median"))
ex1["channel"] = ex1["channel"].fillna(ex1["channel"].mode().iloc[0])

before = len(ex1)
ex1 = ex1.sort_values("loaded_at").drop_duplicates("order_id", keep="last")
print("rows removed:", before - len(ex1))
ex1.sort_values("order_id")
''')
md("""
Note the order: the lecture says *deduplicate before imputing* (slide 28). Here imputation came first, as the exercise lists it, so the outdated row of order 102 (age 39, replaced later by 41) was still in the Astana median: orders 105 and 109 got 40 instead of 41. Swapping the two steps is the cleaner solution:
""")
code('''
ex1b = pd.read_csv(StringIO(EX1_CSV), na_values=["-", "?"])
ex1b = ex1b.sort_values("loaded_at").drop_duplicates("order_id", keep="last")
ex1b["age_missing"] = ex1b["age"].isna().astype(int)
ex1b["age"] = ex1b["age"].fillna(ex1b.groupby("city")["age"].transform("median"))
ex1b["channel"] = ex1b["channel"].fillna(ex1b["channel"].mode().iloc[0])
ex1b.sort_values("order_id")
''')

md("""
## Exercise 2. Encode and scale without leakage (slide 31)

1. Generate 100 orders (seed 7) with date, city and amount; split by date: September train, October test.
2. Fit `OneHotEncoder(handle_unknown='ignore')` and `StandardScaler` on train only; transform both parts.
3. Write `validate()` for the test part: no missing values, amount ≥ 0; print shapes and problems.
""")
code('''
rng = np.random.default_rng(7)
n = 100
ex2 = pd.DataFrame({
    "date": pd.Timestamp("2026-09-01") + pd.to_timedelta(rng.integers(0, 61, n), unit="D"),
    "city": rng.choice(["Almaty", "Astana", "Shymkent", "Karaganda"], n, p=[0.4, 0.3, 0.2, 0.1]),
    "amount_kzt": rng.lognormal(mean=9.4, sigma=0.4, size=n).round(),
})
ex2.loc[ex2["date"].dt.month == 10, "city"] = ex2["city"].replace({"Karaganda": "Aktobe"})  # new city in October
train = ex2[ex2["date"].dt.month == 9]
test = ex2[ex2["date"].dt.month == 10]

encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train[["city"]])
scaler = StandardScaler().fit(train[["amount_kzt"]])


def transform(part):
    return np.hstack([encoder.transform(part[["city"]]), scaler.transform(part[["amount_kzt"]])])


X_train, X_test = transform(train), transform(test)
print("train:", X_train.shape, "| test:", X_test.shape)
print("encoder categories (from train only):", encoder.categories_[0].tolist())
print(f"scaled amount mean: train {X_train[:, -1].mean():.3f}, test {X_test[:, -1].mean():.3f}")
''')
code('''
def validate_part(df):
    problems = []
    if df.isna().any().any():
        problems.append(f"missing values: {df.isna().sum()[lambda s: s > 0].to_dict()}")
    if (df["amount_kzt"] < 0).any():
        problems.append(f"negative amounts: {int((df['amount_kzt'] < 0).sum())}")
    return problems


print("test problems:", validate_part(test) or "none")
broken = test.copy()
broken.iloc[0, broken.columns.get_loc("amount_kzt")] = -500
broken.iloc[1, broken.columns.get_loc("city")] = None
print("broken test problems:", validate_part(broken))
''')

# ---------------------------------------------------------------------------
md("""
## Self-check answers (slide 33)

1. **Why does an integer column become float64, and how to keep it integer?** `NaN` is a float, so a NumPy integer column with gaps is upcast to `float64`. Use the nullable `Int64` dtype (`astype("Int64")` or `dtype={"col": "Int64"}` in `read_csv`).
2. **Five quality dimensions.** Completeness (`notna().mean()`), validity (`(amount > 0).mean()`), uniqueness (`duplicated().sum()`), consistency (`isin(reference).mean()`), timeliness (`(dates <= run_date).mean()`).
3. **Half of web orders have no amount, app orders are complete. Why not drop them?** The gap is not random (it depends on the channel, MAR): dropping would remove half of web orders and bias every result towards the app. It also looks like a bug to fix at the source.
4. **Why median rather than mean for amounts?** Amounts are skewed; one large order moves the mean far away (199,660 vs 12,500 in the lecture example), the median barely moves.
5. **One value 80× larger but z < 3 in a sample of 10.** The outlier inflates both the mean and the standard deviation; with n = 10 the largest possible |z| is (n − 1)/√n ≈ 2.85, so it can never pass 3.
6. **Why not Almaty = 1, Astana = 2, Shymkent = 3?** A linear model would treat the codes as quantities: Shymkent = 3 × Almaty, and "Astana is between them". One-hot keeps the cities equal and unordered.
7. **Data leakage in preprocessing; prevention for a scaler.** Information from the test period or from the target reaches training; e.g. a scaler fitted on all rows uses October's mean. Fit the scaler on training data only, then transform train and test with the same parameters (best inside a `Pipeline`).
8. **Why not only `assert` in production checks?** `assert` is removed with `python -O`, stops at the first failure and gives a poor message. Production checks should collect every problem and raise explicit exceptions (or quarantine the file).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}
out_path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out_path)
print("written", out_path, len(cells), "cells")
