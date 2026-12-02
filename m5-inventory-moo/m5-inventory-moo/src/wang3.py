import glob, numpy as np, pandas as pd
MS = ["Gauss-MOO", "LGB-NB-MOO", "Proposed (Hybrid-NB-MOO)"]
def match(P, m, vfill):
    tc, tf = [], []
    for sd in (1, 2, 3):
        v = P[(P.method == m) & (P.window == "B") & (P.seed == sd)]; v = v[v.fill >= vfill]
        if not len(v): v = P[(P.method == m) & (P.window == "B") & (P.seed == sd)].nlargest(1, "fill")
        sol = v.loc[v.cost.idxmin(), "sol"]; c = P[(P.method == m) & (P.window == "C") & (P.seed == sd) & (P.sol == sol)].iloc[0]
        tc.append(c.cost); tf.append(c.fill)
    return np.mean(tc), np.mean(tf)
rows = []
for store, out in [("CA_1", "out"), ("TX_1", "out_TX_1"), ("WI_1", "out_WI_1")]:
    P = pd.read_csv(f"{out}/pareto_base.csv")
    W = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{out}/wang_baseline_s*.csv"))])
    for tau, g in W.groupby("tau"):
        for var, vf, tc, tf, ex in [("Wang-style", "val_fill", "test_cost", "test_fill", "w_lgb"), ("Wang-style+m", "plus_val_fill", "plus_test_cost", "plus_test_fill", "m_plus")]:
            r = dict(store=store, tau=tau, variant=var, nseeds=len(g), base_cost=g[tc].mean(), base_cost_sd=g[tc].std(ddof=1) if len(g) > 1 else np.nan,
                     base_fill=g[tf].mean(), extra=",".join(f"{x:g}" for x in g[ex].round(2)))
            for m in MS:
                c, f = match(P, m, g[vf].mean()); r[m + "_cost"] = c; r[m + "_fill"] = f
                r[m + "_dom"] = (c < r["base_cost"]) and (f > r["base_fill"])
            rows.append(r)
R = pd.DataFrame(rows); R.to_csv("out/wang_compare3.csv", index=False)
pd.set_option("display.width", 300); print(R.round(4).drop(columns=[m + "_fill" for m in MS[:2]]).to_string())
for v in ["Wang-style", "Wang-style+m"]:
    s = R[R.variant == v]
    print(v, {m: f"{int(s[m+'_dom'].sum())}/{len(s)}" for m in MS},
          "proposed cost diff % mean:", round(100 * ((s[MS[2] + "_cost"] / s.base_cost) - 1).mean(), 2))

# front-based check: cheapest out-of-sample front policy reaching the baseline's test fill rate (per run, then averaged)
F = []
for store, out in [("CA_1", "out"), ("TX_1", "out_TX_1"), ("WI_1", "out_WI_1")]:
    P = pd.read_csv(f"{out}/pareto_base.csv")
    W = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{out}/wang_baseline_s*.csv"))])
    for tau, g in W.groupby("tau"):
        for var, tc, tf in [("Wang-style", "test_cost", "test_fill"), ("Wang-style+m", "plus_test_cost", "plus_test_fill")]:
            r = dict(store=store, tau=tau, variant=var, base_cost=g[tc].mean(), base_fill=g[tf].mean())
            for m in MS:
                cs = []
                for sd in (1, 2, 3):
                    t = P[(P.method == m) & (P.window == "C") & (P.seed == sd) & (P.fill >= r["base_fill"])]
                    cs.append(t.cost.min() if len(t) else np.nan)
                r[m] = np.nanmean(cs); r[m + "_n"] = int(np.sum(~np.isnan(cs)))
            F.append(r)
F = pd.DataFrame(F); F.to_csv("out/wang_front3.csv", index=False)
print(F.round(2).to_string())
for v in ["Wang-style", "Wang-style+m"]:
    s = F[F.variant == v]
    for m in MS:
        d = 100 * (s[m] / s.base_cost - 1)
        print(v, m, "cheaper in", int((d < 0).sum()), "/", len(s), "mean saving %", round(-d.mean(), 2), "range", round(-d.max(), 2), round(-d.min(), 2))
