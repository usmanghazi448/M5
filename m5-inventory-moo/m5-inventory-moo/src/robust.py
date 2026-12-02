"""Extra analyses for reviewer issues: margin-based totals, Wang matched-fill, cross-store tests."""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
P = pd.read_csv(f"{OUT}/pareto_base.csv")
MO = ["Gauss-MOO", "TSB-NB-MOO", "LGB-NB-MOO", "Proposed (Hybrid-NB-MOO)"]
T = pd.read_csv(f"{OUT}/topsis_policies_base.csv")
print(T.columns.tolist()[:12])
# margin based totals for TOPSIS policies (test window)
rows = []
for g in [0.3, 0.5, 1.0]:
    for m in MO + ["Classic (Gauss-95%-EOQ)"]:
        sub = P[(P.method == m) & (P.window == "C")]
        best = []
        for sd, s in sub.groupby("seed"):
            v = P[(P.method == m) & (P.window == "B") & (P.seed == sd)].set_index("sol")
            sol = (v.cost + g * v.lost_value).idxmin()
            c = s.set_index("sol").loc[sol]
            best.append(c.cost + g * c.lost_value)
        rows.append(dict(margin=g, method=m, best_total_mean=np.mean(best), best_total_std=np.std(best, ddof=1) if len(best) > 1 else 0))
R = pd.DataFrame(rows); print(R.round(2).to_string()); R.to_csv(f"{OUT}/margin_totals.csv", index=False)

# Wang-style baseline: validation-matched comparison (no test-set selection)
W = pd.read_csv(f"{OUT}/wang_baseline.csv"); rows = []
for _, w in W.iterrows():
    r = dict(tau=w.tau, wang_val_fill=w.val_fill, wang_test_cost=w.test_cost, wang_test_fill=w.test_fill)
    for m in ["Gauss-MOO", "LGB-NB-MOO", "Proposed (Hybrid-NB-MOO)"]:
        tc, tf = [], []
        for sd in (1, 2, 3):
            v = P[(P.method == m) & (P.window == "B") & (P.seed == sd)]
            v = v[v.fill >= w.val_fill]
            sol = v.loc[v.cost.idxmin(), "sol"]
            c = P[(P.method == m) & (P.window == "C") & (P.seed == sd) & (P.sol == sol)].iloc[0]
            tc.append(c.cost); tf.append(c.fill)
        r[m + "_cost"] = np.mean(tc); r[m + "_fill"] = np.mean(tf)
    rows.append(r)
WC = pd.DataFrame(rows); WC.to_csv(f"{OUT}/wang_compare.csv", index=False)
pd.set_option("display.width", 250); print(WC.round(4).to_string())
