"""Baseline in the spirit of Wang, Kang, Spiliotis & Petropoulos (2026), arXiv:2606.04900.

Their idea: combine probabilistic forecasts by linear pooling, with the combination weights chosen
by a multi-objective EA that trades off probabilistic accuracy (DRPS) against inventory cost;
the replenishment level is a fixed quantile (tau) of the combined forecast; one weighting is chosen
from the Pareto set by the ideal-point method.

Our re-implementation, adapted to the multi-period lost-sales setting of this paper:
  components   : Negative Binomial predictive distributions built on LightGBM, MLP and TSB means
                 (per-item dispersion from the previous window, as in the proposed framework)
  combination  : linear pool  F_w = sum_j w_j F_j,  w on the simplex
  policy       : s = tau-quantile of the pooled protection-period distribution, Q = EOQ (m = 1)
  objectives   : (1) mean daily DRPS, (2) total cost = holding + ordering + lost-sales value
  optimiser    : NSGA-II (2 objectives) on the validation window; ideal-point selection
  service      : tau in {0.80, 0.90, 0.95, 0.97, 0.99, 0.995}; each selected weighting is evaluated on test
Differences from the original are deliberate and documented: base learners, multi-period simulation,
NSGA-II instead of NSGA-III (equivalent for two objectives).
"""
import numpy as np, pandas as pd, sys, json, time
from scipy.stats import nbinom
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
L, K, HRATE, WARM = 2, 1.0, 0.25, 7
TAUS = [0.80, 0.90, 0.95, 0.97, 0.99, 0.995]
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
MGRID = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
Z = np.load(f"{OUT}/forecasts.npz"); items = pd.read_csv(f"{OUT}/items.csv")
CLS = items.sbc.values; CLASSES = ["smooth", "erratic", "intermittent", "lumpy"]; COMP = ["lgb", "mlp", "tsb"]
F = {f: {k: Z[f"{k}_{f}"].astype(float) for k in ["y", "price", "avail"] + COMP} for f in "ABC"}
for f in "ABC":
    a = F[f]["avail"] == 1
    for k in COMP: F[f][k] = np.where(a, np.nan_to_num(F[f][k]), 0.0)

def nb_disp(y, mu, avail):
    m = avail == 1
    e2 = np.where(m, (y - mu) ** 2 - mu, 0).sum(1); mu2 = np.where(m, mu ** 2, 0).sum(1)
    r = np.clip(np.where(e2 > 1e-9, mu2 / np.maximum(e2, 1e-9), 100.0), 0.05, 100.0)
    lr = np.log(r); out = lr.copy()
    for c in CLASSES: rows = CLS == c; out[rows] = 0.5 * lr[rows] + 0.5 * np.median(lr[rows])
    return np.exp(out)

def window(cur, prev):
    d, p = F[cur], F[prev]
    keep = (F["B"]["avail"].sum(1) > 0) & (F["C"]["avail"].sum(1) > 0)
    y = d["y"][keep]; av = d["avail"][keep]
    price = pd.DataFrame(d["price"][keep]).ffill(axis=1).bfill(axis=1).values
    comps = []
    for c in COMP:
        mu = np.maximum(d[c][keep], 0); r = nb_disp(p["y"], p[c], p["avail"])[keep][:, None]
        T = mu.shape[1]; ext = np.concatenate([mu, np.repeat(mu[:, -1:], L, 1)], 1)
        M = sum(ext[:, j:j + T] for j in range(L + 1)); V = sum((ext + ext ** 2 / r)[:, j:j + T] for j in range(L + 1))
        R = M ** 2 / np.maximum(V - M, 1e-9)
        comps.append(dict(mu=mu, r=np.broadcast_to(r, mu.shape), M=M, R=R))
    return y, av, price, comps

def cdf_blocks(comps, key_mu, key_r, q=0.9995):
    """Per-item-bucket CDF tensors (n_b, T, K_b+1) for each component; returns list of (rows, [cdf_j], K)."""
    n = comps[0][key_mu].shape[0]
    cap = np.zeros(n)
    for c in comps:
        m = np.maximum(c[key_mu], 1e-9); rr = c[key_r]
        cap = np.maximum(cap, nbinom.ppf(q, rr, rr / (rr + m)).max(1))
    blocks = []
    edges = [0, 5, 10, 20, 40, 80, 160, 320, 640, 1e9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        rows = np.where((cap >= lo) & (cap < hi))[0]
        if len(rows) == 0: continue
        Kb = int(min(cap[rows].max(), 5000)) + 1; k = np.arange(Kb + 1)[None, None, :]
        cdfs = []
        for c in comps:
            m = np.maximum(c[key_mu][rows], 1e-9)[:, :, None]; rr = c[key_r][rows][:, :, None]
            cdfs.append(nbinom.cdf(k, rr, rr / (rr + m)).astype(np.float32))
        blocks.append((rows, cdfs, Kb))
    return blocks

def drps_gram(blocks, y, av):
    """DRPS(w) = w' G w / n, with G_jl = sum (F_j - 1{y<=k})(F_l - 1{y<=k})."""
    G = np.zeros((3, 3)); n = av.sum()
    for rows, cdfs, Kb in blocks:
        k = np.arange(Kb + 1)[None, None, :]; ind = (y[rows][:, :, None] <= k).astype(np.float32)
        m = (av[rows] == 1)[:, :, None]
        D = [np.where(m, c - ind, 0) for c in cdfs]
        for a in range(3):
            for b in range(a, 3):
                G[a, b] = G[b, a] = float((D[a] * D[b]).sum())
    return G / n

def pooled_quantile(blocks, w, tau, n, T):
    s = np.zeros((n, T))
    for rows, cdfs, Kb in blocks:
        C = w[0] * cdfs[0] + w[1] * cdfs[1] + w[2] * cdfs[2]
        hit = C >= tau; idx = np.where(hit.any(2), hit.argmax(2), Kb)
        s[rows] = idx
    return s

def simulate(s, Mbar, y, av, price, mult=1.0):
    n, T = y.shape
    h = HRATE * price / 365.0
    pipe = np.zeros((L + 1, n)); hold = orders = dem = sold = lostv = 0.0
    def S_of(t):
        eoq = np.sqrt(2 * K * 365 * Mbar[:, t] / (HRATE * price[:, t]))
        Q = np.where(Mbar[:, t] < 1e-3, 0, np.maximum(np.ceil(mult * eoq), 1))
        return s[:, t] + Q
    onhand = S_of(0).astype(float)
    for t in range(T):
        onhand += pipe[t % (L + 1)]; pipe[t % (L + 1)] = 0
        ip = onhand + pipe.sum(0)
        q = np.where((ip <= s[:, t]) & (av[:, t] == 1), S_of(t) - ip, 0)
        pipe[(t + L) % (L + 1)] += q
        sale = np.minimum(onhand, y[:, t]); onhand -= sale
        if t >= WARM:
            orders += (q > 0).sum(); hold += (onhand * h[:, t]).sum()
            dem += y[:, t].sum(); sold += sale.sum(); lostv += ((y[:, t] - sale) * price[:, t]).sum()
    d = T - WARM
    return dict(cost=(hold + K * orders) / d, hold=hold / d, order_cost=K * orders / d, fill=sold / dem, lost_value=lostv / d,
                total=(hold + K * orders + lostv) / d)

t0 = time.time()
ctx = {}
for cur, prev in (("B", "A"), ("C", "B")):
    y, av, price, comps = window(cur, prev)
    dblocks = cdf_blocks(comps, "mu", "r"); G = drps_gram(dblocks, y, av); del dblocks
    pblocks = cdf_blocks(comps, "M", "R")
    Ms = np.stack([c["M"] for c in comps])
    ctx[cur] = dict(y=y, av=av, price=price, G=G, pblocks=pblocks, Ms=Ms)
    print(f"window {cur}: prepared in {time.time()-t0:.0f}s", flush=True)

def evaluate(w, tau, c, mult=1.0):
    n, T = c["y"].shape
    s = pooled_quantile(c["pblocks"], w, tau, n, T)
    Mbar = np.tensordot(w, c["Ms"], 1) / (L + 1)
    r = simulate(s, Mbar, c["y"], c["av"], c["price"], mult); r["drps"] = float(w @ c["G"] @ w); return r

class WProb(Problem):
    def __init__(self, tau): self.tau = tau; super().__init__(n_var=3, n_obj=2, xl=np.zeros(3), xu=np.ones(3))
    def _evaluate(self, X, out, *a, **k):
        Fv = []
        for x in X:
            w = x / max(x.sum(), 1e-9); r = evaluate(w, self.tau, ctx["B"]); Fv.append([r["drps"], r["total"]])
        out["F"] = np.array(Fv)

rows = []
for tau in TAUS:
    res = minimize(WProb(tau), NSGA2(pop_size=30), ("n_gen", 25), seed=SEED, verbose=False)
    Xs = np.atleast_2d(res.X); Ws = Xs / Xs.sum(1, keepdims=True); Fv = np.atleast_2d(res.F)
    Fn = (Fv - Fv.min(0)) / np.maximum(Fv.max(0) - Fv.min(0), 1e-12); j = int(np.argmin(np.sqrt((Fn ** 2).sum(1))))
    w = Ws[j]; rv = evaluate(w, tau, ctx["B"]); rt = evaluate(w, tau, ctx["C"])
    # "plus" variant: one global EOQ multiplier tuned on validation total cost (same objective as the weights)
    vm = {m: evaluate(w, tau, ctx["B"], m) for m in MGRID}; mb = min(vm, key=lambda m: vm[m]["total"])
    rp = evaluate(w, tau, ctx["C"], mb)
    rows.append(dict(seed=SEED, m_plus=mb, plus_val_cost=vm[mb]["cost"], plus_val_fill=vm[mb]["fill"],
                     plus_test_cost=rp["cost"], plus_test_fill=rp["fill"], plus_test_total=rp["total"], tau=tau, w_lgb=w[0], w_mlp=w[1], w_tsb=w[2], n_pareto=len(Ws),
                     val_cost=rv["cost"], val_fill=rv["fill"], val_drps=rv["drps"],
                     test_cost=rt["cost"], test_hold=rt["hold"], test_order=rt["order_cost"], test_fill=rt["fill"],
                     test_lost_value=rt["lost_value"], test_total=rt["total"], test_drps=rt["drps"]))
    print(f"tau {tau}: w={np.round(w,3)} test cost {rt['cost']:.2f} fill {rt['fill']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/wang_baseline_s{SEED}.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string())
