"""Step 7 - ablation study and significance tests.

A1  Global hybrid (one NNLS weight vector for all classes) + NB + NSGA-II  -> effect of class-conditioning
A2  Proposed forecasts + NB, fixed policy alpha=0.95, m=1 (no optimisation) -> effect of NSGA-II
A3  Proposed forecasts + Gaussian, fixed alpha=0.95, m=1 (= classic)        -> reference
Significance: Wilcoxon signed-rank tests on per-item test RMSSE and per-item pinball loss.
"""
import numpy as np, pandas as pd, sys, os, json
from scipy.optimize import nnls
from scipy.stats import wilcoxon, nbinom, norm

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
Z = np.load(f"{OUT}/forecasts.npz"); items = pd.read_csv(f"{OUT}/items.csv")
CLS = items.sbc.values; CLASSES = ["smooth", "erratic", "intermittent", "lumpy"]; BASE = ["lgb", "mlp", "tsb"]
F = {f: {k: Z[f"{k}_{f}"].astype(float) for k in ["y", "price", "avail", "lgb", "mlp", "tsb", "snaive", "hist"]} for f in "ABC"}
for f in "ABC":
    a = F[f]["avail"] == 1
    for k in ["lgb", "mlp", "tsb", "snaive"]: F[f][k] = np.where(a, np.nan_to_num(F[f][k]), 0.0)
def nb_disp(y, mu, avail):
    m = avail == 1
    e2 = np.where(m, (y - mu) ** 2 - mu, 0).sum(1); mu2 = np.where(m, mu ** 2, 0).sum(1)
    r = np.clip(np.where(e2 > 1e-9, mu2 / np.maximum(e2, 1e-9), 100.0), 0.05, 100.0)
    lr = np.log(r); out = lr.copy()
    for c in CLASSES: rows = CLS == c; out[rows] = 0.5 * lr[rows] + 0.5 * np.median(lr[rows])
    return np.exp(out)
# ---- A1: global hybrid weights
U0 = dict(np.load(f"{OUT}/uncertainty.npz")); Wg = {}
for cur, prev in (("B", "A"), ("C", "B")):
    dp, dc = F[prev], F[cur]; m = dp["avail"] == 1
    w = nnls(np.column_stack([dp[b][m] for b in BASE]), dp["y"][m])[0]; Wg[cur] = np.round(w, 3).tolist()
    hp = sum(w[j] * dp[b] for j, b in enumerate(BASE)); hc = sum(w[j] * dc[b] for j, b in enumerate(BASE))
    U0[f"{cur}_hybglob_nb_mu"] = hc; U0[f"{cur}_hybglob_nb_r"] = nb_disp(dp["y"], hp, dp["avail"])
    if cur == "C": hglob_C = hc
os.makedirs(f"{OUT}/abl", exist_ok=True)
np.savez_compressed(f"{OUT}/abl/uncertainty.npz", **U0); items.to_csv(f"{OUT}/abl/items.csv", index=False)

# ---- significance tests (test window)
y = F["C"]["y"]; av = F["C"]["avail"] == 1; hist = F["C"]["hist"]
scale = np.array([np.mean(np.diff(h[np.argmax(h > 0):]) ** 2) if (h > 0).any() else np.nan for h in hist])
def rmsse(P): return np.sqrt(np.nanmean(np.where(av, (P - y) ** 2, np.nan), 1) / scale)
hyb = U0["C_hyb_nb_mu"]
R = {"Hybrid": rmsse(hyb), "Global hybrid": rmsse(hglob_C), "LightGBM": rmsse(F["C"]["lgb"]), "MLP": rmsse(F["C"]["mlp"]),
     "TSB": rmsse(F["C"]["tsb"]), "Seasonal naive": rmsse(F["C"]["snaive"])}
ok = np.all([np.isfinite(v) for v in R.values()], 0)
rows = []
for k in ["Global hybrid", "LightGBM", "MLP", "TSB", "Seasonal naive"]:
    d = R[k][ok] - R["Hybrid"][ok]; st = wilcoxon(R["Hybrid"][ok], R[k][ok], alternative="less")
    rows.append(dict(comparison=f"Hybrid vs {k}", metric="RMSSE", mean_hybrid=R["Hybrid"][ok].mean(), mean_other=R[k][ok].mean(),
                     share_items_hybrid_better=(d > 0).mean(), p_value=st.pvalue))
# per-item mean pinball at q=0.5 and 0.95: NB vs Gaussian
r = U0["C_hyb_nb_r"][:, None]; mu = np.maximum(hyb, 1e-6); sig = U0["C_hyb_gauss_sigma"][:, None]
for q in (0.5, 0.9, 0.95):
    Qn = nbinom.ppf(q, r, r / (r + mu)); Qg = np.maximum(np.ceil(mu + norm.ppf(q) * sig), 0)
    pin = lambda Q: np.nanmean(np.where(av, np.where(y >= Q, q * (y - Q), (q - 1) * (y - Q)), np.nan), 1)
    a, b = pin(Qn), pin(Qg); m = np.isfinite(a) & np.isfinite(b)
    st = wilcoxon(a[m], b[m], alternative="less")
    rows.append(dict(comparison=f"NB vs Gaussian (q={q})", metric="pinball", mean_hybrid=a[m].mean(), mean_other=b[m].mean(),
                     share_items_hybrid_better=(a[m] < b[m]).mean(), p_value=st.pvalue))
S = pd.DataFrame(rows); S.to_csv(f"{OUT}/significance.csv", index=False)
gm = {"global_weights": Wg, "global_hybrid_test_RMSSE": float(R["Global hybrid"][ok].mean()), "hybrid_test_RMSSE": float(R["Hybrid"][ok].mean())}
json.dump(gm, open(f"{OUT}/abl/global_weights.json", "w"), indent=1)
pd.set_option("display.width", 200); print(S.round(5).to_string()); print(gm)
