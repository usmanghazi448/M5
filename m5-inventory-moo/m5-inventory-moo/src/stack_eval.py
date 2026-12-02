"""Step 3 - hybrid (class-conditional stacking) + uncertainty models + forecast evaluation.

Hybrid: for each SBC demand class c, non-negative weights w_c on [LightGBM, MLP, TSB]
are fitted by NNLS on the *previous* out-of-sample window (A -> used for B, B -> used for C).
Uncertainty: per-item Negative Binomial dispersion r_i estimated by method of moments on the
previous window's residuals (shrunk toward the class median); Gaussian sigma_i for the baseline.
"""
import numpy as np, pandas as pd, sys, json
from scipy.optimize import nnls
from scipy.stats import nbinom, norm

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
Z = np.load(f"{OUT}/forecasts.npz")
items = pd.read_csv(f"{OUT}/items.csv")
CLS = items.sbc.values; CLASSES = ["smooth", "erratic", "intermittent", "lumpy"]
BASE = ["lgb", "mlp", "tsb"]
F = {f: {k: Z[f"{k}_{f}"].astype(float) for k in ["y", "price", "avail", "lgb", "mlp", "tsb", "snaive", "hist"]} for f in "ABC"}
for f in "ABC":
    a = F[f]["avail"] == 1
    for k in ["lgb", "mlp", "tsb", "snaive"]:
        F[f][k] = np.where(a, np.nan_to_num(F[f][k]), 0.0)

def fit_weights(d):
    W = {}
    for c in CLASSES:
        m = (CLS == c)[:, None] & (d["avail"] == 1)
        X = np.column_stack([d[b][m] for b in BASE]); W[c] = nnls(X, d["y"][m])[0]
    return W
def apply_weights(d, W):
    H = np.zeros_like(d["y"])
    for c in CLASSES:
        rows = CLS == c
        H[rows] = sum(W[c][j] * d[b][rows] for j, b in enumerate(BASE))
    return H

def nb_dispersion(y, mu, avail):
    """Per-item NB size r (Var = mu + mu^2/r) by moments, shrunk to class median in log space."""
    m = avail == 1
    e2 = np.where(m, (y - mu) ** 2 - mu, 0).sum(1)
    mu2 = np.where(m, mu ** 2, 0).sum(1)
    r = np.where(e2 > 1e-9, mu2 / np.maximum(e2, 1e-9), 100.0)
    r = np.clip(r, 0.05, 100.0)
    lr = np.log(r); out = lr.copy()
    for c in CLASSES:
        rows = CLS == c; out[rows] = 0.5 * lr[rows] + 0.5 * np.median(lr[rows])
    return np.exp(out)
def gauss_sigma(y, mu, avail):
    m = avail == 1
    return np.sqrt(np.where(m, (y - mu) ** 2, 0).sum(1) / np.maximum(m.sum(1), 1))

out, weights, metrics, prob = {}, {}, [], []
for cur, prev in (("B", "A"), ("C", "B")):
    dp, dc = F[prev], F[cur]
    Wprev_in = fit_weights(dp)            # in-sample weights on prev window -> prev-window hybrid for dispersion
    Wcur = Wprev_in                       # weights used for the current window (fitted only on past data)
    weights[cur] = {c: dict(zip(BASE, np.round(w, 3).tolist())) for c, w in Wcur.items()}
    dp["hyb"] = apply_weights(dp, Wprev_in); dc["hyb"] = apply_weights(dc, Wcur)
    # ---------------- point accuracy
    hist = dc["hist"]
    scale = np.array([np.mean(np.diff(h[np.argmax(h > 0):]) ** 2) if (h > 0).any() else np.nan for h in hist])
    pm = np.nan_to_num(np.nanmean(np.where(dc["avail"] == 1, dc["price"], np.nan), 1))
    rev = hist[:, -28:].sum(1) * pm; wts = rev / rev.sum()   # revenue weights (last 28 days of history)
    av = dc["avail"] == 1
    for mname in ["snaive", "tsb", "mlp", "lgb", "hyb"]:
        e = np.where(av, dc[mname] - dc["y"], np.nan)
        mse = np.nanmean(e ** 2, 1); rmsse = np.sqrt(mse / scale)
        ok = np.isfinite(rmsse)
        metrics.append(dict(fold=cur, model=mname, MAE=np.nanmean(np.abs(e)), RMSE=np.sqrt(np.nanmean(e ** 2)),
                            RMSSE=np.mean(rmsse[ok]), WRMSSE=np.sum(wts[ok] * rmsse[ok]) / wts[ok].sum(),
                            Bias=np.nanmean(e)))
    # ---------------- uncertainty models (estimated on previous window)
    unc = {"hyb_nb": ("hyb", "nb"), "lgb_nb": ("lgb", "nb"), "tsb_nb": ("tsb", "nb"), "hyb_gauss": ("hyb", "gauss")}
    for uname, (mname, kind) in unc.items():
        mu = np.maximum(dc[mname], 1e-6)
        if kind == "nb":
            r = nb_dispersion(dp["y"], dp[mname], dp["avail"]); out[f"{cur}_{uname}_r"] = r
        else:
            s = gauss_sigma(dp["y"], dp[mname], dp["avail"]); out[f"{cur}_{uname}_sigma"] = s
        out[f"{cur}_{uname}_mu"] = dc[mname]
        row = dict(fold=cur, model=uname)
        for q in (0.5, 0.75, 0.9, 0.95, 0.99):
            if kind == "nb":
                R = r[:, None]; Q = nbinom.ppf(q, R, R / (R + mu))
            else:
                Q = np.maximum(np.ceil(mu + norm.ppf(q) * s[:, None]), 0)
            e = dc["y"] - Q
            pin = np.where(e >= 0, q * e, (q - 1) * e)
            row[f"pinball_{q}"] = pin[av].mean()
            row[f"cover_{q}"] = (dc["y"] <= Q)[av].mean()
        prob.append(row)
    out[f"{cur}_y"] = dc["y"]; out[f"{cur}_price"] = dc["price"]; out[f"{cur}_avail"] = dc["avail"]

np.savez_compressed(f"{OUT}/uncertainty.npz", **out)
pd.DataFrame(metrics).round(4).to_csv(f"{OUT}/point_metrics.csv", index=False)
pd.DataFrame(prob).round(4).to_csv(f"{OUT}/prob_metrics.csv", index=False)
json.dump(weights, open(f"{OUT}/hybrid_weights.json", "w"), indent=1)
print(pd.DataFrame(metrics).round(4).to_string())
print(pd.DataFrame(prob).round(4).to_string())
print(json.dumps(weights, indent=1))
