"""Step 6 - extra paper figures (all generated from the experiment outputs)."""
import numpy as np, pandas as pd, json, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import nbinom

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"; FIG = sys.argv[2] if len(sys.argv) > 2 else "fig"
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titlelocation": "left", "savefig.dpi": 200})
BLUE, ORANGE, AQUA, YELLOW, GREY, INK = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c", "#3a3a3a"
CLASSES = ["smooth", "erratic", "intermittent", "lumpy"]
CCOL = dict(zip(CLASSES, [BLUE, ORANGE, AQUA, YELLOW])); CMK = dict(zip(CLASSES, ["o", "s", "^", "D"]))
items = pd.read_csv(f"{OUT}/items.csv")
def grid(ax): ax.grid(alpha=0.25, lw=0.6)

# ---------- Fig 1: framework diagram
fig, ax = plt.subplots(figsize=(10, 4.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0.45, 4.2)
def box(x, y, w, h, title, body, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08", fc=col, ec=INK, lw=0.8, alpha=0.18))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08", fc="none", ec=INK, lw=0.8))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontweight="bold", fontsize=9)
    ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=7.8, linespacing=1.35)
def arrow(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1))
box(0.05, 1.0, 1.75, 2.6, "1. M5 data", "Walmart store CA_1\n3,049 items, daily\nsales, prices,\nevents, SNAP\n\nSBC demand classes\n(ADI, CV²)", GREY)
box(2.1, 1.0, 1.85, 2.6, "2. Base forecasters", "Seasonal naive\nTSB (intermittent)\nLightGBM (Tweedie)\nMLP (neural)\n\nlag ≥ 7 features,\nrolling folds", BLUE)
box(4.25, 1.0, 1.85, 2.6, "3. Uncertainty-aware\nhybrid", "\nClass-conditional\nNNLS stacking\n\nNegative Binomial\npredictive distribution\n(per-item dispersion)", BLUE)
box(6.4, 1.0, 1.75, 2.6, "4. NSGA-II", "Decision variables:\nservice quantile α_c\nEOQ multiplier m_c\n(per demand class)\n\nmin cost\nmax fill rate", ORANGE)
box(8.45, 1.0, 1.5, 2.6, "5. Decision", "Pareto front\n\nTOPSIS selection\n\nOut-of-sample\ntest evaluation", AQUA)
for x1, x2 in ((1.8, 2.1), (3.95, 4.25), (6.1, 6.4), (8.15, 8.45)): arrow(x1, 2.3, x2, 2.3)
ax.text(7.28, 0.62, "(s,S) lost-sales simulation · lead time L · holding 25%/yr · K per order", ha="center", fontsize=7.8, color=INK)
arrow(7.28, 0.75, 7.28, 1.0)
ax.text(0.05, 4.05, "Proposed uncertainty-aware hybrid ML + multi-objective inventory framework", fontsize=11, va="top")
fig.savefig(f"{FIG}/fig01_framework.png", bbox_inches="tight"); plt.close(fig)

# ---------- Fig 2: store-level daily sales with experimental windows
long = pd.read_pickle(f"{OUT}/long.pkl")
tot = long.groupby("date").y.sum(); day = long.groupby("date").day.first()
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(tot.index, tot.values, color=BLUE, lw=0.9)
for (a, b, lab, c) in ((1690, 1773, "Fold A", GREY), (1774, 1857, "Validation", ORANGE), (1858, 1941, "Test", AQUA)):
    d0, d1 = day[day == a].index[0], day[day == b].index[0]
    ax.axvspan(d0, d1, color=c, alpha=0.15, lw=0); ax.text(d0, tot.max() * 1.02, lab, fontsize=8.5, color=INK)
ax.set_ylabel("Units sold per day (CA_1)"); ax.set_title("Store-level daily unit sales and experimental windows", pad=14); grid(ax)
fig.tight_layout(); fig.savefig(f"{FIG}/fig02_sales_windows.png"); plt.close(fig)

# ---------- Fig 3: SBC classification (ADI vs CV^2)
it = items[np.isfinite(items.adi) & np.isfinite(items.cv2)]
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for c in CLASSES:
    s = it[it.sbc == c]
    ax.scatter(s.adi, s.cv2, s=9, alpha=0.55, color=CCOL[c], marker=CMK[c], label=f"{c} (n={(items.sbc==c).sum()})", lw=0)
ax.axvline(1.32, color=INK, lw=0.9, ls="--"); ax.axhline(0.49, color=INK, lw=0.9, ls="--")
ax.set_xscale("log"); ax.set_xlabel("Average inter-demand interval, ADI (days, log scale)"); ax.set_ylabel("Squared coefficient of variation, CV²")
ax.set_ylim(0, 2.6); ax.legend(frameon=False, fontsize=8, markerscale=1.8)
ax.set_title("SBC demand classification of 3,049 items (d_1325–1689)"); grid(ax)
fig.tight_layout(); fig.savefig(f"{FIG}/fig03_sbc_classes.png"); plt.close(fig)

# ---------- Fig 5: RMSSE by demand class and model (test)
Z = np.load(f"{OUT}/forecasts.npz"); U = np.load(f"{OUT}/uncertainty.npz")
y = Z["y_C"].astype(float); av = Z["avail_C"] == 1; hist = Z["hist_C"].astype(float)
scale = np.array([np.mean(np.diff(h[np.argmax(h > 0):]) ** 2) if (h > 0).any() else np.nan for h in hist])
preds = {"Seasonal naive": Z["snaive_C"], "TSB": Z["tsb_C"], "MLP": Z["mlp_C"], "LightGBM": Z["lgb_C"], "Hybrid": U["C_hyb_nb_mu"]}
tab = {}
for m, P in preds.items():
    P = np.where(av, np.nan_to_num(P.astype(float)), 0)
    r = np.sqrt(np.nanmean(np.where(av, (P - y) ** 2, np.nan), 1) / scale)
    tab[m] = [np.nanmean(r[(items.sbc == c).values & np.isfinite(r)]) for c in CLASSES]
T = pd.DataFrame(tab, index=CLASSES); T.round(4).to_csv(f"{OUT}/rmsse_by_class.csv")
fig, ax = plt.subplots(figsize=(7.6, 3.8)); w = 0.16; x = np.arange(4)
cols = [GREY, AQUA, YELLOW, ORANGE, BLUE]
for j, m in enumerate(T.columns):
    ax.bar(x + (j - 2) * w, T[m], w * 0.9, color=cols[j], label=m)
ax.set_xticks(x, [f"{c}\n(n={(items.sbc==c).sum()})" for c in CLASSES]); ax.set_ylabel("Mean RMSSE (test)")
ax.legend(frameon=False, ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.13))
ax.set_title("Forecast accuracy by demand class", pad=24); grid(ax); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{FIG}/fig05_rmsse_by_class.png"); plt.close(fig)

# ---------- Fig 6: hybrid stacking weights (test window)
W = json.load(open(f"{OUT}/hybrid_weights.json"))["C"]
M = np.array([[W[c][b] for b in ["lgb", "mlp", "tsb"]] for c in CLASSES])
fig, ax = plt.subplots(figsize=(5.4, 3.4))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=0.7, aspect="auto")
for i in range(4):
    for j in range(3): ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", color="white" if M[i, j] > 0.45 else INK)
ax.set_xticks(range(3), ["LightGBM", "MLP", "TSB"]); ax.set_yticks(range(4), CLASSES)
ax.spines[:].set_visible(False); fig.colorbar(im, ax=ax, shrink=0.8, label="NNLS weight")
ax.set_title("Class-conditional hybrid weights")
fig.tight_layout(); fig.savefig(f"{FIG}/fig06_hybrid_weights.png"); plt.close(fig)

# ---------- Fig 7: LightGBM feature importance
imp = pd.read_csv(f"{OUT}/lgb_importance.csv", index_col=0).iloc[:, 0]; imp = (imp / imp.sum() * 100).head(15)[::-1]
fig, ax = plt.subplots(figsize=(6.4, 4.4)); ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
for i, v in enumerate(imp.values): ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8)
ax.set_xlabel("Share of total gain (%)"); ax.set_title("LightGBM feature importance (top 15, test fold)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig07_feature_importance.png"); plt.close(fig)

# ---------- Fig 9: calibration (nominal vs empirical coverage)
pr = pd.read_csv(f"{OUT}/prob_metrics.csv"); pr = pr[pr.fold == "C"]; qs = [0.5, 0.75, 0.9, 0.95, 0.99]
lab = {"hyb_nb": ("Hybrid + NB (proposed)", BLUE, "o"), "hyb_gauss": ("Hybrid + Gaussian", ORANGE, "s"),
       "tsb_nb": ("TSB + NB", AQUA, "^"), "lgb_nb": ("LightGBM + NB", YELLOW, "D")}
fig, ax = plt.subplots(figsize=(5.4, 4.4)); ax.plot([0.45, 1], [0.45, 1], color=GREY, lw=1, ls="--", label="Perfect calibration")
for u, (n, c, mk) in lab.items():
    r = pr[pr.model == u].iloc[0]; ax.plot(qs, [r[f"cover_{q}"] for q in qs], color=c, marker=mk, lw=2, ms=6, label=n)
ax.set_xlabel("Nominal quantile level"); ax.set_ylabel("Empirical share of demand ≤ quantile")
ax.set_xlim(0.45, 1.01); ax.set_ylim(0.45, 1.01); ax.legend(frameon=False, fontsize=8); grid(ax)
ax.set_title("Calibration of predictive distributions (test)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig09_calibration.png"); plt.close(fig)

# ---------- Fig 10: example probabilistic forecasts, one item per class
mu = U["C_hyb_nb_mu"]; r = U["C_hyb_nb_r"]; dates = pd.date_range("2016-02-22", periods=84)  # d_1858 = 2016-02-22
rev = hist[:, -84:].sum(1)
fig, axs = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True)
for ax, c in zip(axs.flat, CLASSES):
    idx = np.where((items.sbc == c).values & av.all(1))[0]
    i = idx[np.argsort(rev[idx])[int(len(idx) * 0.75)]]           # 75th-percentile-volume item of the class
    R = r[i]; m = np.maximum(mu[i], 1e-6); P = R / (R + m)
    lo, hi = nbinom.ppf(0.05, R, P), nbinom.ppf(0.95, R, P); q1, q3 = nbinom.ppf(0.25, R, P), nbinom.ppf(0.75, R, P)
    ax.fill_between(dates, lo, hi, step="mid", color=BLUE, alpha=0.15, lw=0, label="90% interval")
    ax.fill_between(dates, q1, q3, step="mid", color=BLUE, alpha=0.3, lw=0, label="50% interval")
    ax.plot(dates, mu[i], color=BLUE, lw=1.6, label="Hybrid mean")
    ax.scatter(dates, y[i], s=10, color=INK, zorder=3, label="Actual")
    ax.set_title(f"{c}: {items.item_id[i]}", fontsize=9.5); grid(ax)
axs[0, 0].legend(frameon=False, fontsize=7.5, ncol=2); fig.autofmt_xdate()
fig.supylabel("Units / day"); fig.suptitle("Hybrid-NB probabilistic forecasts on the test window (one item per class)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(f"{FIG}/fig10_example_forecasts.png"); plt.close(fig)

# ---------- Fig 12: validation vs test front for the proposed method (generalisation)
P = pd.read_csv(f"{OUT}/pareto_base.csv"); pm = P[(P.method == "Proposed (Hybrid-NB-MOO)") & (P.seed == 1)]
v = pm[pm.window == "B"].sort_values("cost"); t = pm[pm.window == "C"].set_index("sol").loc[v.sol]
fig, ax = plt.subplots(figsize=(6.6, 4.2))
ax.plot(v.cost, 100 * v.fill, color=GREY, marker="o", ms=3.5, lw=1.6, label="Validation (optimised)")
ax.plot(t.cost, 100 * t.fill, color=BLUE, marker="o", ms=3.5, lw=1.6, label="Test (same policies)")
ax.set_xlim(200, 340); ax.set_ylim(95.5, 100); ax.set_xlabel("Holding + ordering cost (USD/day)"); ax.set_ylabel("Fill rate (%)")
ax.legend(frameon=False, loc="lower right"); grid(ax); ax.set_title("Out-of-sample generalisation of the Pareto policies")
fig.tight_layout(); fig.savefig(f"{FIG}/fig12_val_vs_test.png"); plt.close(fig)

# ---------- Fig 13: cost breakdown of TOPSIS-selected policies (test)
S = pd.read_csv(f"{OUT}/summary_base.csv", index_col=0)
cl = P[(P.method.str.startswith("Classic")) & (P.window == "C")].iloc[0]
rows = [("Classic\n(Gauss-95%-EOQ)", cl.hold, cl.order_cost, cl.lost_value)] + \
       [(m.replace(" (Hybrid-NB-MOO)", "\n(Hybrid-NB-MOO)"), S.loc[m, "TOPSIS_test_hold_mean"], S.loc[m, "TOPSIS_test_order_mean"],
         S.loc[m, "TOPSIS_test_lostvalue_mean"]) for m in ["Gauss-MOO", "TSB-NB-MOO", "LGB-NB-MOO", "Proposed (Hybrid-NB-MOO)"]]
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(len(rows))
h = [r[1] for r in rows]; o = [r[2] for r in rows]; l = [r[3] for r in rows]
ax.bar(x, h, 0.55, color=BLUE, label="Holding cost", edgecolor="white", lw=2)
ax.bar(x, o, 0.55, bottom=h, color=ORANGE, label="Ordering cost", edgecolor="white", lw=2)
ax.bar(x, l, 0.55, bottom=np.add(h, o), color=GREY, label="Lost-sales value (revenue)", edgecolor="white", lw=2)
for i in range(len(rows)): ax.text(i, h[i] + o[i] + l[i] + 4, f"{h[i]+o[i]+l[i]:.0f}", ha="center", fontsize=8.5)
ax.set_xticks(x, [r[0] for r in rows], fontsize=8); ax.set_ylabel("USD per day (test window)")
ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.12))
ax.set_title("Cost composition of TOPSIS-selected policies", pad=22); grid(ax); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{FIG}/fig13_cost_breakdown.png"); plt.close(fig)

# ---------- Fig 14: sensitivity (two panels, one measure each)
sd = pd.read_csv(f"{OUT}/sensitivity_summary.csv"); sc = list(dict.fromkeys(sd.scenario))
mcol = {"Gauss-MOO": ORANGE, "LGB-NB-MOO": YELLOW, "Proposed (Hybrid-NB-MOO)": BLUE}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8)); x = np.arange(len(sc)); w = 0.26
for j, m in enumerate(mcol):
    d = sd[sd.method == m].set_index("scenario").loc[sc]
    axs[0].plot(x + (j - 1) * 0.12, d.HV, ls="none", marker=["s", "D", "o"][j], ms=8, color=mcol[m], label=m)
    g = sd[sd.method == "Gauss-MOO"].set_index("scenario").loc[sc]
    if m != "Gauss-MOO":
        axs[1].bar(x + (j - 1.5) * w, 100 * (1 - d.cost_fill97 / g.cost_fill97), w * 0.9, color=mcol[m], label=m)
axs[0].set_ylim(0.60, 0.665); axs[0].set_ylabel("Hypervolume (test, higher is better)"); axs[0].set_title("Pareto-front quality")
axs[1].set_ylabel("Cost saving vs Gauss-MOO at 97% fill (%)"); axs[1].set_title("Cost saving at 97% fill rate")
for a in axs: a.set_xticks(x, sc, fontsize=8); grid(a); a.set_axisbelow(True)
axs[0].legend(frameon=False, fontsize=7.5, loc="upper left"); axs[1].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(f"{FIG}/fig14_sensitivity.png"); plt.close(fig)
print(T.round(3).to_string())
