"""Step 2 - base forecasters on three rolling folds.

Fold A: train <= d_1689, forecast d_1690..1773  (used only to fit stacking weights / dispersion for fold B)
Fold B: train <= d_1773, forecast d_1774..1857  (VALIDATION: NSGA-II policy optimisation)
Fold C: train <= d_1857, forecast d_1858..1941  (TEST: out-of-sample evaluation)

Base models: seasonal naive (y_{t-7}), TSB (Teunter-Syntetos-Babai), LightGBM (Tweedie), MLP.
Every model uses only information up to day t-7 when forecasting day t.
"""
import numpy as np, pandas as pd, lightgbm as lgb, sys, time
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
SEED = 42
long = pd.read_pickle(f"{OUT}/long.pkl")
items = pd.read_csv(f"{OUT}/items.csv")
ID = items.id.values
FOLDS = {"A": (1689, 1690, 1773), "B": (1773, 1774, 1857), "C": (1857, 1858, 1941)}

FEATS = ["item_id", "dept_id", "cat_id", "sbc", "wday", "month", "mday", "event", "snap",
         "sell_price", "price_rel", "price_chg",
         "lag_7", "lag_8", "lag_14", "lag_21", "lag_28", "lag_35", "lag_364",
         "rmean7_7", "rmean7_28", "rmean7_56", "rstd7_28", "rzero7_28", "days_since_sale"]
NUM = [f for f in FEATS if f not in ("item_id", "dept_id", "cat_id", "sbc", "event", "wday", "month")]

def to_matrix(df, col, d0, d1):
    """items x days matrix (rows ordered like items.csv)."""
    sub = df[(df.day >= d0) & (df.day <= d1)]
    m = sub.pivot(index="id", columns="day", values=col).reindex(ID)
    return m.values

# ---------------- TSB and seasonal naive (computed once over full history, lag-7 information)
Y = long.pivot(index="id", columns="day", values="y").reindex(ID)
days = Y.columns.values; Yv = Y.values
def tsb(Yv, a=0.1, b=0.05):
    n, T = Yv.shape
    p = np.full(n, 0.5); z = np.where(Yv[:, :28].sum(1) > 0, Yv[:, :28].sum(1) / np.maximum((Yv[:, :28] > 0).sum(1), 1), 0.0)
    F = np.zeros((n, T))
    for t in range(T):
        occ = Yv[:, t] > 0
        p = np.where(occ, p + b * (1 - p), p - b * p)
        z = np.where(occ, z + a * (Yv[:, t] - z), z)
        F[:, t] = p * z  # forecast made after observing day t
    return F
Ftsb = tsb(Yv)
def shift_pred(F, lag=7):
    P = np.full_like(F, np.nan); P[:, lag:] = F[:, :-lag]; return P
P_tsb = shift_pred(Ftsb, 7)           # forecast for day t made at t-7
P_snaive = shift_pred(Yv, 7)

res = {}
for name, (cut, d0, d1) in FOLDS.items():
    t0 = time.time()
    tr = long[(long.day <= cut) & (long.available == 1)]
    te = long[(long.day >= d0) & (long.day <= d1)].copy()
    # ---- LightGBM (Tweedie handles the zero mass of intermittent demand)
    params = dict(objective="tweedie", tweedie_variance_power=1.1, learning_rate=0.05, num_leaves=127,
                  min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=0.1, verbose=-1, seed=SEED, num_threads=2)
    dtr = lgb.Dataset(tr[FEATS], tr.y)
    t_l = time.time(); model = lgb.train(params, dtr, num_boost_round=600); t_l = time.time() - t_l
    te["p_lgb"] = model.predict(te[FEATS])
    if name == "C":
        imp = pd.Series(model.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
        imp.to_csv(f"{OUT}/lgb_importance.csv")
    # ---- MLP (neural component of the hybrid) on standardised numeric + one-hot calendar/dept
    def design(df, scaler=None):
        X = df[NUM].fillna(0).values.astype(np.float32)
        X[:, NUM.index("lag_364")] = np.log1p(X[:, NUM.index("lag_364")])
        if scaler is None: scaler = StandardScaler().fit(X)
        X = scaler.transform(X)
        oh = pd.get_dummies(df[["dept_id", "event"]].astype(str)).reindex(columns=OH_COLS, fill_value=0).values
        wd = np.eye(7)[df.wday.values - 1]
        return np.hstack([X, oh, wd]).astype(np.float32), scaler
    OH_COLS = pd.get_dummies(long[["dept_id", "event"]].astype(str).drop_duplicates()).columns
    samp = tr.sample(n=min(400_000, len(tr)), random_state=SEED)
    Xtr, sc = design(samp)
    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), learning_rate_init=1e-3, batch_size=1024, max_iter=25,
                       early_stopping=True, n_iter_no_change=4, random_state=SEED)
    t_m = time.time(); mlp.fit(Xtr, samp.y.values); t_m = time.time() - t_m
    te["p_mlp"] = np.clip(mlp.predict(design(te, sc)[0]), 0, None)
    # unavailable (not yet launched) item-days get zero forecast
    for c in ("p_lgb", "p_mlp"):
        te.loc[te.available == 0, c] = 0.0
    sel = (days >= d0) & (days <= d1)
    res[name] = dict(
        y=to_matrix(te, "y", d0, d1), price=to_matrix(te, "sell_price", d0, d1),
        avail=to_matrix(te, "available", d0, d1),
        lgb=to_matrix(te, "p_lgb", d0, d1), mlp=to_matrix(te, "p_mlp", d0, d1),
        tsb=P_tsb[:, sel], snaive=P_snaive[:, sel],
        # history needed for RMSSE scaling and price fill
        hist=Yv[:, days <= cut])
    print(f"fold {name}: train rows {len(tr):,}  time {time.time()-t0:.0f}s  lgb_fit {t_l:.0f}s  mlp_fit {t_m:.0f}s", flush=True)

np.savez_compressed(f"{OUT}/forecasts.npz", **{f"{k}_{f}": v for f, d in res.items() for k, v in d.items()})
print("saved")
