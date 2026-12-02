"""Merge seed 1 with seeds 2-3 for all sensitivity scenarios; summarise; redraw Figure 14."""
import subprocess, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titlelocation": "left"})
BLUE, ORANGE, YELLOW = "#257de0", "#f47230", "#f2a600"
SC = [("L=1", "L1"), ("L=2 (base)", None), ("L=4", "L4"), ("K=0.5", "K05"), ("K=2.0", "K2"), ("h=15%", "H15"), ("h=35%", "H35")]
rows = []
for name, tag in SC:
    t3 = "base" if tag is None else tag + "3"
    if tag is not None:
        a = pd.read_csv(f"out/pareto_{tag}.csv"); b = pd.read_csv(f"out/pareto_{tag}s.csv")
        pd.concat([a, b[~b.method.str.startswith("Classic")]]).to_csv(f"out/pareto_{t3}.csv", index=False)
        subprocess.run(["python3", "-I", "src/analyze.py", "out", "fig", t3], capture_output=True, check=True)
    s = pd.read_csv(f"out/summary_{t3}.csv"); p = pd.read_csv(f"out/pareto_{t3}.csv")
    c = p[p.method.str.startswith("Classic") & (p.window == "C")].iloc[0]
    for _, r in s.iterrows():
        if r.method == "TSB-NB-MOO": continue
        rows.append(dict(scenario=name, method=r.method, HV=r.HV_test_mean, HV_sd=r.HV_test_std,
                         c97=r["cost@fill97_mean"], c97_sd=r["cost@fill97_std"], c99=r["cost@fill99_mean"], c99_sd=r["cost@fill99_std"],
                         ccl=r["cost@classic_fill_mean"], ccl_sd=r["cost@classic_fill_std"], classic_cost=c.cost, classic_fill=c.fill))
S = pd.DataFrame(rows); S.to_csv("out/sensitivity_summary3.csv", index=False)
pd.set_option("display.width", 250); print(S.round(4).to_string())
# paired tests over scenarios x seeds (same HV normalisation as analyze.py)
from scipy.stats import wilcoxon
from pymoo.indicators.hv import HV
hv = HV(ref_point=np.array([1.0, 1.0])); MO = ["Gauss-MOO", "TSB-NB-MOO", "LGB-NB-MOO", "Proposed (Hybrid-NB-MOO)"]; Q = []
for name, tag in SC:
    p = pd.read_csv(f"out/pareto_{'base' if tag is None else tag + '3'}.csv"); p["lost"] = 1 - p.fill
    te = p[(p.window == "C") & p.method.isin(MO)]; cref = 1.1 * te.cost.max()
    for m in ["Gauss-MOO", "LGB-NB-MOO", "Proposed (Hybrid-NB-MOO)"]:
        for sd in (1, 2, 3):
            t = te[(te.method == m) & (te.seed == sd)]; F = np.column_stack([t.cost / cref, t.lost / 0.30]); F = F[(F < 1).all(1)]
            Q.append(dict(sc=name, m=m, seed=sd, HV=hv(F), c97=t[t.fill >= 0.97].cost.min(), c99=t[t.fill >= 0.99].cost.min()))
Q = pd.DataFrame(Q); Q.to_csv("out/sensitivity_perseed3.csv", index=False)
for b in ["Gauss-MOO", "LGB-NB-MOO"]:
    for met, alt in [("HV", "greater"), ("c97", "less"), ("c99", "less")]:
        W = Q.pivot_table(index=["sc", "seed"], columns="m", values=met); d = W["Proposed (Hybrid-NB-MOO)"] - W[b]
        wins = (d > 0).sum() if met == "HV" else (d < 0).sum()
        print(f"Proposed vs {b} {met}: mean diff {d.mean():.4f}, wins {wins}/{len(d)}, Wilcoxon p={wilcoxon(d, alternative=alt).pvalue:.2g}")
# Figure 14
sc = [n for n, _ in SC]; mcol = {"Gauss-MOO": ORANGE, "LGB-NB-MOO": YELLOW, "Proposed (Hybrid-NB-MOO)": BLUE}
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9)); x = np.arange(len(sc)); w = 0.3
g = S[S.method == "Gauss-MOO"].set_index("scenario").loc[sc]
for j, m in enumerate(mcol):
    d = S[S.method == m].set_index("scenario").loc[sc]
    axs[0].errorbar(x + (j - 1) * 0.14, d.HV, yerr=d.HV_sd, ls="none", marker=["s", "D", "o"][j], ms=7, capsize=3, color=mcol[m], label=m)
    if m != "Gauss-MOO":
        sv = 100 * (1 - d.c97 / g.c97); err = 100 * d.c97_sd / g.c97
        axs[1].bar(x + (j - 1.5) * w, sv, w * 0.9, yerr=err, capsize=2, color=mcol[m], label=m)
axs[0].set_ylabel("Hypervolume (test, higher is better)"); axs[0].set_title("Pareto-front quality")
axs[1].set_ylabel("Cost saving vs Gauss-MOO at 97% fill (%)"); axs[1].set_title("Cost saving at 97% fill rate")
for a in axs: a.set_xticks(x, sc, fontsize=8); a.grid(alpha=0.25, lw=0.6); a.set_axisbelow(True)
axs[0].legend(frameon=False, fontsize=7.5, loc="lower left"); axs[1].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig("fig/fig14_sensitivity.png", dpi=200); print("fig ok")
