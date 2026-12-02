import numpy as np, pandas as pd
from pymoo.indicators.hv import HV
from scipy.stats import wilcoxon, ttest_rel
MO = ["Gauss-MOO", "TSB-NB-MOO", "LGB-NB-MOO", "Proposed (Hybrid-NB-MOO)"]
hv = HV(ref_point=np.array([1.0, 1.0])); rows = []; pm = []
for store, out in [("CA_1", "out"), ("TX_1", "out_TX_1"), ("WI_1", "out_WI_1")]:
    df = pd.read_csv(f"{out}/pareto_base.csv"); df["lost"] = 1 - df.fill
    te = df[(df.window == "C") & df.method.isin(MO)]; c_ref = 1.1 * te.cost.max()
    cl = df[df.method.str.startswith("Classic") & (df.window == "C")].iloc[0]
    for m in MO:
        for sd in sorted(df[df.method == m].seed.unique()):
            t = df[(df.method == m) & (df.seed == sd) & (df.window == "C")]
            F = np.column_stack([t.cost / c_ref, t.lost / 0.30]); F = F[(F < 1).all(1)]
            r = dict(store=store, method=m, seed=sd, HV=hv(F) if len(F) else 0)
            for tg in (0.97, 0.99):
                ok = t[t.fill >= tg]; r[f"c{int(tg*100)}"] = ok.cost.min() if len(ok) else np.nan
            ok = t[t.fill >= cl.fill]; r["c_classic"] = ok.cost.min() if len(ok) else np.nan
            r["classic_cost"], r["classic_fill"] = cl.cost, cl.fill
            rows.append(r)
    p = pd.read_csv(f"{out}/point_metrics.csv"); p = p[p.fold == "C"].set_index("model")
    q = pd.read_csv(f"{out}/prob_metrics.csv"); q = q[q.fold == "C"].set_index("model")
    pm.append(dict(store=store, **{f"WRMSSE_{k}": p.loc[k, "WRMSSE"] for k in ["snaive", "tsb", "mlp", "lgb", "hyb"]},
                   pin50_nb=q.loc["hyb_nb", "pinball_0.5"], pin50_g=q.loc[[i for i in q.index if "gauss" in i][0], "pinball_0.5"]))
R = pd.DataFrame(rows); R.to_csv("out/stores_perseed.csv", index=False)
S = R.groupby(["store", "method"], sort=False).agg(["mean", "std"]).drop(columns="seed")
S.columns = [f"{a}_{b}" for a, b in S.columns]; S.round(4).to_csv("out/stores_summary.csv")
pd.set_option("display.width", 250); print(S.round(4).to_string())
PM = pd.DataFrame(pm); PM.round(4).to_csv("out/stores_point.csv", index=False); print(PM.round(4).to_string())
W = R.pivot_table(index=["store", "seed"], columns="method", values=["HV", "c97", "c99"])
for base in ["LGB-NB-MOO", "Gauss-MOO", "TSB-NB-MOO"]:
    for met in ["HV", "c97", "c99"]:
        d = W[met]["Proposed (Hybrid-NB-MOO)"] - W[met][base]
        alt = "greater" if met == "HV" else "less"
        print(f"Proposed vs {base} {met}: mean diff {d.mean():.4f}, wins {(d > 0).sum() if met=='HV' else (d < 0).sum()}/{len(d)}, "
              f"Wilcoxon p={wilcoxon(d, alternative=alt).pvalue:.4f}, paired t p={ttest_rel(W[met]['Proposed (Hybrid-NB-MOO)'], W[met][base], alternative=alt).pvalue:.4f}")
