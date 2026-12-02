"""Fixed (non-optimised) policies alpha=0.95, m=1 under each uncertainty model, test and validation windows."""
import sys, numpy as np, pandas as pd
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
sys.argv = ["x", OUT, "2", "1.0", "fixed", "1"]
exec(open("src/sim_opt.py").read().split("yB, avB, pB = window")[0])
rows = []
for f in ("B", "C"):
    y, av, p = window(f)
    for un in ["hyb_gauss", "hyb_nb", "lgb_nb", "tsb_nb"]:
        tab, dbar = s_table(f, un); gi = np.argmin(np.abs(GRID - 0.95))
        r = simulate(np.full((1, N), gi), np.ones((1, N)), f, tab, dbar, y, av, p)
        rows.append(dict(window=f, model=un, alpha=round(GRID[gi], 4), **{k: float(v[0]) for k, v in r.items()}))
d = pd.DataFrame(rows); d.to_csv(f"{OUT}/fixed_policies.csv", index=False); print(d.round(4).to_string())
