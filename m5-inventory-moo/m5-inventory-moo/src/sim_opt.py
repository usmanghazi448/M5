"""Step 4 - inventory simulation + NSGA-II policy optimisation.

Inventory system (assumptions, not in M5 data; stated in the paper):
  daily periodic review, (s,S) policy, lead time L days, lost sales,
  holding cost h = 25%/year of unit price, fixed ordering cost K per order line,
  7-day warm-up excluded from all metrics.
Policy per item i (class c) on day t:
  s_it = alpha_c-quantile of demand over the protection period [t, t+L] (from the forecast distribution)
  S_it = s_it + Q_it,  Q_it = ceil(m_c * EOQ_it), EOQ_it = sqrt(2*K*365*mu_it / (0.25*p_it))  (m_c = EOQ multiplier)
Decision variables (8): alpha_c (service quantile) and m_c in [0.25, 4] for the four SBC classes.
The classic policy (alpha=0.95, m=1) lies inside this search space.
Objectives: f1 = holding + ordering cost (USD/day), f2 = 1 - fill rate (lost-sales fraction).
Policies are optimised on VALIDATION (d_1774-1857) and re-evaluated on TEST (d_1858-1941).
"""
import numpy as np, pandas as pd, sys, json, time
from scipy.stats import nbinom, norm
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
L = int(sys.argv[2]) if len(sys.argv) > 2 else 2
K = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
TAG = sys.argv[4] if len(sys.argv) > 4 else "base"
SEEDS = [int(s) for s in (sys.argv[5] if len(sys.argv) > 5 else "1,2,3").split(",")]
POP, GEN, WARM = 100, 120, 7
HRATE = float(sys.argv[7]) if len(sys.argv) > 7 else 0.25
U = np.load(f"{OUT}/uncertainty.npz")
items = pd.read_csv(f"{OUT}/items.csv")
CLASSES = ["smooth", "erratic", "intermittent", "lumpy"]
cls_idx_all = items.sbc.map({c: i for i, c in enumerate(CLASSES)}).values
GRID = 1 - np.geomspace(0.5, 0.005, 40)            # service quantiles 0.50 ... 0.995

# items available in both windows
keep = (U["B_avail"].sum(1) > 0) & (U["C_avail"].sum(1) > 0)
CI = cls_idx_all[keep]; N = keep.sum()

def window(f):
    y = U[f"{f}_y"][keep]; av = U[f"{f}_avail"][keep]
    p = pd.DataFrame(U[f"{f}_price"][keep]).ffill(axis=1).bfill(axis=1).values
    return y, av, p

def pad_sum(mu, L):
    """protection-period sums over [t, t+L]; last day's value repeated beyond the window."""
    T = mu.shape[1]; ext = np.concatenate([mu, np.repeat(mu[:, -1:], L, 1)], 1)
    return sum(ext[:, j:j + T] for j in range(L + 1))

def s_table(f, uname):
    """precompute reorder points for every grid quantile: (G, N, T) int32."""
    mu = np.maximum(U[f"{f}_{uname}_mu"][keep], 0)
    M = pad_sum(mu, L); dbar = M / (L + 1)
    if uname.endswith("nb"):
        r = U[f"{f}_{uname}_r"][keep][:, None]
        V = pad_sum(mu + mu ** 2 / r, L)
        rt = M ** 2 / np.maximum(V - M, 1e-9); pp = rt / (rt + np.maximum(M, 1e-12))
        tab = np.stack([nbinom.ppf(a, rt, pp) for a in GRID])
    else:
        sig = U[f"{f}_{uname}_sigma"][keep][:, None]
        tab = np.stack([np.ceil(M + norm.ppf(a) * sig * np.sqrt(L + 1)) for a in GRID])
    tab = np.where(M[None] < 1e-3, 0, np.maximum(np.nan_to_num(tab), 0))
    return tab.astype(np.int32), dbar

def simulate(s_idx, k, f, tab, dbar, y, av, price, eoq=False):
    """vectorised over P policies. s_idx: (P, N) grid index, k: (P, N) days of cover."""
    P = s_idx.shape[0]; T = y.shape[1]; ar = np.arange(N)
    h = HRATE * price / 365.0
    pipe = np.zeros((L + 1, P, N)); hold = np.zeros(P); orders = np.zeros(P)
    dem = 0.0; sold = np.zeros(P); lostv = np.zeros(P)
    def sS(t):
        s = tab[:, :, t][s_idx, ar]
        eoq_t = np.sqrt(2 * K * 365 * dbar[:, t] / (HRATE * price[:, t]))[None]
        Q = np.ceil(k * eoq_t)            # k = EOQ multiplier (k = 1 -> classic EOQ)
        Q = np.where(dbar[:, t][None] < 1e-3, 0, np.maximum(Q, 1))
        return s, s + Q
    onhand = sS(0)[1].astype(float)
    for t in range(T):
        onhand += pipe[t % (L + 1)]; pipe[t % (L + 1)] = 0
        ip = onhand + pipe.sum(0)
        s, S = sS(t)
        q = np.where((ip <= s) & (av[:, t][None] == 1), S - ip, 0)
        pipe[(t + L) % (L + 1)] += q
        d = y[:, t][None]
        sale = np.minimum(onhand, d); onhand -= sale
        if t >= WARM:
            orders += (q > 0).sum(1); hold += (onhand * h[:, t][None]).sum(1)
            dem += y[:, t].sum(); sold += sale.sum(1); lostv += ((d - sale) * price[:, t][None]).sum(1)
    days = T - WARM
    return dict(cost=(hold + K * orders) / days, hold=hold / days, order_cost=K * orders / days,
                fill=sold / dem, lost_value=lostv / days, orders=orders / days)

def decode(X):
    idx = np.clip(np.round(X[:, :4]), 0, len(GRID) - 1).astype(int)
    return idx[:, CI], X[:, 4:][:, CI]

class InvProblem(Problem):
    def __init__(self, ctx):
        self.ctx = ctx
        super().__init__(n_var=8, n_obj=2, xl=np.r_[[0] * 4, [0.25] * 4], xu=np.r_[[len(GRID) - 1] * 4, [4.0] * 4])
    def _evaluate(self, X, out, *a, **kw):
        si, k = decode(X); r = simulate(si, k, *self.ctx)
        out["F"] = np.column_stack([r["cost"], 1 - r["fill"]])

yB, avB, pB = window("B"); yC, avC, pC = window("C")
METHODS = {"Global-Hybrid-NB-MOO": "hybglob_nb", "Gauss-MOO": "hyb_gauss", "TSB-NB-MOO": "tsb_nb", "LGB-NB-MOO": "lgb_nb", "Proposed (Hybrid-NB-MOO)": "hyb_nb"}
if len(sys.argv) > 6:   # optional subset of methods, e.g. "Gauss-MOO|Proposed (Hybrid-NB-MOO)"
    METHODS = {k: v for k, v in METHODS.items() if k in sys.argv[6].split("|")}
results, fronts = [], {}
t0 = time.time()
# ---- classic baseline: hybrid point forecast + Gaussian safety stock (95%) + EOQ, no optimisation
for f, (y, av, p) in (("B", (yB, avB, pB)), ("C", (yC, avC, pC))):
    tab, dbar = s_table(f, "hyb_gauss")
    gi = np.argmin(np.abs(GRID - 0.95))
    r = simulate(np.full((1, N), gi), np.ones((1, N)), f, tab, dbar, y, av, p)
    results.append(dict(method="Classic (Gauss-95%-EOQ)", window=f, seed=0, sol=0, **{k: v[0] for k, v in r.items()}))
for mname, un in METHODS.items():
    tabB, dB = s_table("B", un); tabC, dC = s_table("C", un)
    for seed in SEEDS:
        res = minimize(InvProblem(("B", tabB, dB, yB, avB, pB)), NSGA2(pop_size=POP), ("n_gen", GEN), seed=seed, verbose=False)
        Xs = np.atleast_2d(res.X)
        for f, ctx in (("B", ("B", tabB, dB, yB, avB, pB)), ("C", ("C", tabC, dC, yC, avC, pC))):
            si, k = decode(Xs); r = simulate(si, k, *ctx)
            for j in range(len(Xs)):
                results.append(dict(method=mname, window=f, seed=seed, sol=j, **{kk: v[j] for kk, v in r.items()},
                                    **{f"alpha_{c}": GRID[int(round(Xs[j, i]))] for i, c in enumerate(CLASSES)},
                                    **{f"k_{c}": Xs[j, 4 + i] for i, c in enumerate(CLASSES)}))
        print(f"{mname} seed {seed}: {len(Xs)} Pareto solutions, {time.time()-t0:.0f}s", flush=True)

df = pd.DataFrame(results)
df.to_csv(f"{OUT}/pareto_{TAG}.csv", index=False)
print("N items:", N, " L:", L, " K:", K)
