"""Step 5 - summarise Pareto results (hypervolume, cost at target fill rates, TOPSIS policy) + figures."""
import numpy as np, pandas as pd, sys, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"; FIG = sys.argv[2] if len(sys.argv) > 2 else "fig"
TAG = sys.argv[3] if len(sys.argv) > 3 else "base"
df = pd.read_csv(f"{OUT}/pareto_{TAG}.csv"); df["lost"] = 1 - df.fill
MO = ["Gauss-MOO", "TSB-NB-MOO", "LGB-NB-MOO", "Proposed (Hybrid-NB-MOO)"]
COL = {"Proposed (Hybrid-NB-MOO)": "#257de0", "Gauss-MOO": "#f47230", "TSB-NB-MOO": "#00b894", "LGB-NB-MOO": "#f2a600"}
MK = {"Proposed (Hybrid-NB-MOO)": "o", "Gauss-MOO": "s", "TSB-NB-MOO": "^", "LGB-NB-MOO": "D"}
CLASSES = ["smooth", "erratic", "intermittent", "lumpy"]
classic = df[df.method.str.startswith("Classic")].set_index("window")

# common normalisation for hypervolume (test window)
te = df[(df.window == "C") & df.method.isin(MO)]
c_ref = 1.1 * te.cost.max(); l_ref = 0.30
hv = HV(ref_point=np.array([1.0, 1.0]))
def topsis(F):
    N = F / np.sqrt((F ** 2).sum(0)); best, worst = N.min(0), N.max(0)
    dp = np.sqrt(((N - best) ** 2).sum(1)); dn = np.sqrt(((N - worst) ** 2).sum(1)); return np.argmax(dn / (dp + dn))
rows, pol = [], []
for m in MO:
    for seed in sorted(df[df.method == m].seed.unique()):
        v = df[(df.method == m) & (df.seed == seed) & (df.window == "B")].sort_values("sol")
        t = df[(df.method == m) & (df.seed == seed) & (df.window == "C")].sort_values("sol")
        F = np.column_stack([t.cost / c_ref, t.lost / l_ref]); F = F[(F < 1).all(1)]
        r = dict(method=m, seed=seed, HV_test=hv(F) if len(F) else 0.0)
        for tgt in (0.95, 0.97, 0.99):
            ok = t[t.fill >= tgt]; r[f"cost@fill{int(tgt*100)}"] = ok.cost.min() if len(ok) else np.nan
        ok = t[t.fill >= classic.loc["C"].fill]; r["cost@classic_fill"] = ok.cost.min() if len(ok) else np.nan
        ok = t[t.cost <= classic.loc["C"].cost]; r["fill@classic_cost"] = ok.fill.max() if len(ok) else np.nan
        j = topsis(v[["cost", "lost"]].values); sel_v, sel_t = v.iloc[j], t.iloc[j]
        r.update(TOPSIS_val_cost=sel_v.cost, TOPSIS_val_fill=sel_v.fill, TOPSIS_test_cost=sel_t.cost,
                 TOPSIS_test_hold=sel_t.hold, TOPSIS_test_order=sel_t.order_cost, TOPSIS_test_fill=sel_t.fill,
                 TOPSIS_test_lostvalue=sel_t.lost_value, TOPSIS_test_orders=sel_t.orders)
        rows.append(r)
        pol.append(dict(method=m, seed=seed, **{f"alpha_{c}": sel_v[f"alpha_{c}"] for c in CLASSES},
                        **{f"k_{c}": sel_v[f"k_{c}"] for c in CLASSES}))
R = pd.DataFrame(rows)
summ = R.groupby("method", sort=False).agg(["mean", "std"]).drop(columns="seed")
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ.round(4).to_csv(f"{OUT}/summary_{TAG}.csv")
pd.DataFrame(pol).round(3).to_csv(f"{OUT}/topsis_policies_{TAG}.csv", index=False)
cl = classic.loc["C"]
print("Classic test:", dict(cost=round(cl.cost, 2), fill=round(cl.fill, 4), hold=round(cl.hold, 2),
                            order=round(cl.order_cost, 2), lost_value=round(cl.lost_value, 2), orders=round(cl.orders, 1)))
pd.set_option("display.width", 250)
print(summ.round(4).T.to_string())
print(pd.DataFrame(pol).round(3).to_string())

# ---------------- figure: test-window Pareto fronts (all seeds pooled, non-dominated)
if TAG == "base":
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for m in MO:
        t = te[te.method == m]; F = t[["cost", "lost"]].values
        nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
        P = t.iloc[nd].sort_values("cost")
        ax.plot(P.cost, 100 * P.fill, color=COL[m], marker=MK[m], ms=4.5, lw=2, label=m)
    ax.scatter([cl.cost], [100 * cl.fill], marker="X", s=90, color="#3a3a3a", zorder=5, label="Classic (Gauss-95%-EOQ)")
    ax.set_xlabel("Holding + ordering cost (USD/day, store CA_1)"); ax.set_ylabel("Fill rate (%)")
    ax.set_title("Test-window Pareto fronts (policies optimised on validation)", fontsize=11, loc="left")
    ax.grid(alpha=0.25, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right"); ax.set_ylim(95.5, 100); ax.set_xlim(205, 330)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_pareto_test.png", dpi=200); plt.close(fig)

    # forecasting accuracy figure
    pm = pd.read_csv(f"{OUT}/point_metrics.csv"); pm = pm[pm.fold == "C"]
    names = {"snaive": "Seasonal naive", "tsb": "TSB", "mlp": "MLP", "lgb": "LightGBM", "hyb": "Hybrid (proposed)"}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.barh([names[m] for m in pm.model], pm.WRMSSE, color=["#9c9c9c"] * 4 + ["#257de0"], height=0.55)
    for y_, v in enumerate(pm.WRMSSE): ax.text(v + 0.01, y_, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel("WRMSSE on test window (lower is better)"); ax.set_xlim(0, 1.2)
    ax.spines[["top", "right"]].set_visible(False); ax.set_title("Point forecast accuracy, d_1858–1941", fontsize=11, loc="left")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_forecast_wrmsse.png", dpi=200); plt.close(fig)

    # pinball loss by quantile
    pr = pd.read_csv(f"{OUT}/prob_metrics.csv"); pr = pr[pr.fold == "C"]
    qs = [0.5, 0.75, 0.9, 0.95, 0.99]
    lab = {"hyb_nb": ("Hybrid + NB (proposed)", "#257de0", "o"), "hyb_gauss": ("Hybrid + Gaussian", "#f47230", "s"),
           "tsb_nb": ("TSB + NB", "#00b894", "^"), "lgb_nb": ("LightGBM + NB", "#f2a600", "D")}
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for u, (n, c, mk) in lab.items():
        rr = pr[pr.model == u].iloc[0]; ax.plot(qs, [rr[f"pinball_{q}"] for q in qs], color=c, marker=mk, lw=2, ms=6, label=n)
    ax.set_xlabel("Quantile level"); ax.set_ylabel("Mean pinball loss (units)")
    ax.set_title("Probabilistic accuracy on test window", fontsize=11, loc="left")
    ax.grid(alpha=0.25, lw=0.6); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_pinball.png", dpi=200); plt.close(fig)
print("done")
