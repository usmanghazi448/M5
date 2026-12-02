"""Step 1 - data preparation for the M5 inventory experiment.

Scope: store CA_1 (3,049 items), days d_1100..d_1941.
All lag features use lag >= 7, so every forecast for day t only uses
sales observed up to day t-7 (a 7-day-ahead forecast; longer than the
lead time + review period used in the inventory simulation).
"""
import numpy as np, pandas as pd, sys, os

DATA = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
STORE = sys.argv[3] if len(sys.argv) > 3 else "CA_1"
D0, DMAX = 1100, 1941
SNAP = "snap_" + STORE.split("_")[0]
os.makedirs(OUT, exist_ok=True)

sales = pd.read_csv(f"{DATA}/sales_train_evaluation.csv")
sales = sales[sales.store_id == STORE].reset_index(drop=True)
cal = pd.read_csv(f"{DATA}/calendar.csv")
prices = pd.read_csv(f"{DATA}/sell_prices.csv")
prices = prices[prices.store_id == STORE]

# ---- SBC demand classification (Syntetos-Boylan-Croston) on d_1325..d_1689 (pre-experiment year)
hist = sales[[f"d_{i}" for i in range(1325, 1690)]].values.astype(float)
def sbc(row):
    nz = np.nonzero(row)[0]
    if len(nz) < 2:
        return "lumpy", np.inf, np.nan
    adi = len(row) / len(nz)  # average inter-demand interval
    sizes = row[nz]
    cv2 = (sizes.std() / sizes.mean()) ** 2
    if adi < 1.32:
        cls = "smooth" if cv2 < 0.49 else "erratic"
    else:
        cls = "intermittent" if cv2 < 0.49 else "lumpy"
    return cls, adi, cv2
res = [sbc(r) for r in hist]
sales["sbc"] = [r[0] for r in res]; sales["adi"] = [r[1] for r in res]; sales["cv2"] = [r[2] for r in res]

# ---- long format
dcols = [f"d_{i}" for i in range(D0, DMAX + 1)]
ids = ["id", "item_id", "dept_id", "cat_id", "sbc"]
long = sales[ids + dcols].melt(id_vars=ids, var_name="d", value_name="y")
long["day"] = long.d.str[2:].astype(int)
long = long.merge(cal[["d", "wm_yr_wk", "wday", "month", "event_type_1", SNAP, "date"]], on="d", how="left")
long = long.merge(prices[["item_id", "wm_yr_wk", "sell_price"]], on=["item_id", "wm_yr_wk"], how="left")
long = long.sort_values(["id", "day"]).reset_index(drop=True)
long["date"] = pd.to_datetime(long.date)
long["mday"] = long.date.dt.day
long["snap"] = long[SNAP]

g = long.groupby("id", sort=False)
y = g.y
for L in (7, 8, 14, 21, 28, 35, 364):
    long[f"lag_{L}"] = y.shift(L)
lag7 = g["lag_7"]
for w in (7, 28, 56):
    long[f"rmean7_{w}"] = lag7.transform(lambda s: s.rolling(w, min_periods=1).mean())
long["rstd7_28"] = lag7.transform(lambda s: s.rolling(28, min_periods=2).std())
long["rzero7_28"] = g["lag_7"].transform(lambda s: (s == 0).astype(float).rolling(28, min_periods=1).mean())
# days since last sale, as of t-7
def dsls(s):
    v = s.values; out = np.full(len(v), np.nan); last = -1
    for i in range(len(v)):
        if i >= 7:
            if v[i - 7] > 0: last = i - 7
            out[i] = (i - last) if last >= 0 else 999
    return pd.Series(out, index=s.index)
long["days_since_sale"] = g.y.transform(dsls)
# price features (prices are known in advance)
long["price_mean"] = g.sell_price.transform("mean")
long["price_rel"] = long.sell_price / long.price_mean
long["price_chg"] = long.sell_price / g.sell_price.shift(7) - 1
long["available"] = long.sell_price.notna().astype(int)
long["event"] = long.event_type_1.fillna("none")

for c in ["item_id", "dept_id", "cat_id", "event", "sbc"]:
    long[c] = long[c].astype("category")
long = long.drop(columns=["d", "event_type_1", "wm_yr_wk"])
long = long[long.day >= D0 + 56].reset_index(drop=True)
long.to_pickle(f"{OUT}/long.pkl")
sales[["id", "item_id", "dept_id", "cat_id", "sbc", "adi", "cv2"]].to_csv(f"{OUT}/items.csv", index=False)
print(long.shape)
print(sales.sbc.value_counts())
print(f"zero share in {STORE} (d1100-1941):", (long.y == 0).mean().round(3))
