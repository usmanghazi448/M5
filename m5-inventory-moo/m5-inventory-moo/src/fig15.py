import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 12, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold"})
MO = ["Gauss-MOO", "TSB-NB-MOO", "LGB-NB-MOO", "Proposed (Hybrid-NB-MOO)"]
COL = {"Proposed (Hybrid-NB-MOO)": "#257de0", "Gauss-MOO": "#f47230", "TSB-NB-MOO": "#00b894", "LGB-NB-MOO": "#f2a600"}
S = pd.read_csv("out/stores_summary.csv")
fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))
stores = ["CA_1", "TX_1", "WI_1"]; w = 0.2; x = np.arange(3)
for j, m in enumerate(MO):
    d = S[S.method == m].set_index("store").loc[stores]
    b = ax[0].bar(x + (j - 1.5) * w, d.HV_mean, w * 0.92, yerr=d.HV_std, color=COL[m], label=m.replace(" (Hybrid-NB-MOO)", ""), capsize=3)
    for xi, v in zip(x + (j - 1.5) * w, d.HV_mean): ax[0].text(xi, v + 0.0015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, rotation=90)
ax[0].set_xticks(x); ax[0].set_xticklabels(stores); ax[0].set_ylim(0.62, 0.69); ax[0].set_ylabel("Test-window hypervolume")
ax[0].legend(loc="upper left", fontsize=10, ncol=2, frameon=False); ax[0].grid(axis="y", alpha=0.3)
ax[0].text(0.5, -0.2, "(a)", transform=ax[0].transAxes, ha="center", fontsize=13)
P = pd.read_csv("out/pareto_base.csv"); W = pd.concat([pd.read_csv(f"out/wang_baseline_s{i}.csv") for i in (1, 2, 3)]).groupby("tau", as_index=False).mean()
for m in ["Gauss-MOO", "LGB-NB-MOO", "Proposed (Hybrid-NB-MOO)"]:
    t = P[(P.method == m) & (P.window == "C")].sort_values("cost")
    nd = t[t.fill >= t.fill.cummax()]; nd = nd[(nd.fill > 0.975)]
    ax[1].plot(nd.cost, 100 * nd.fill, "-", color=COL[m], lw=2, label=m.replace(" (Hybrid-NB-MOO)", ""))
ax[1].plot(W.test_cost, 100 * W.test_fill, "P", color="#6c3483", ms=11, mec="white", mew=1.5, label="Wang-style combination")
for _, r in W.iterrows(): ax[1].annotate(f"τ={r.tau:g}", (r.test_cost, 100 * r.test_fill), textcoords="offset points", xytext=(6, -12), fontsize=9)
c = P[P.method.str.startswith("Classic") & (P.window == "C")].iloc[0]
ax[1].plot(c.cost, 100 * c.fill, "X", color="black", ms=11, label="Classic (Gauss-95%-EOQ)")
ax[1].set_xlim(205, 290); ax[1].set_ylim(97.5, 99.8); ax[1].set_xlabel("Holding + ordering cost (USD/day)"); ax[1].set_ylabel("Fill rate (%)")
ax[1].legend(loc="lower right", fontsize=10, frameon=False); ax[1].grid(alpha=0.3)
ax[1].text(0.5, -0.2, "(b)", transform=ax[1].transAxes, ha="center", fontsize=13)
plt.tight_layout(); plt.savefig("fig/fig15_stores_wang.png", dpi=200, bbox_inches="tight"); print("ok")
