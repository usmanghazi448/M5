# Negative Binomial Uncertainty and Multi-Objective Policy Optimization for Inventory Management under Intermittent Retail Demand

Code for the paper *"Negative Binomial Uncertainty and Multi-Objective Policy Optimization for Inventory Management under Intermittent Retail Demand: Evidence from the M5 Dataset"* (Azhar, Zahid, Riaz, Amjad, Dewi and Ahmad, submitted to *Logistics*, MDPI).

The framework:

1. classifies items into SBC demand classes;
2. forecasts with seasonal naive, TSB, LightGBM and an MLP, using lag ≥ 7 features;
3. combines them with class-conditional NNLS stacking;
4. wraps the hybrid mean in a Negative Binomial predictive distribution;
5. optimizes class-specific (s,S) lost-sales policies with NSGA-II (cost vs. fill rate);
6. selects one policy with TOPSIS.

Evaluation is out of sample on Walmart stores CA_1, TX_1 and WI_1.

## Setup

```bash
git clone https://github.com/usmanghazi448/M5.git
cd M5/m5-inventory-moo/m5-inventory-moo
pip install -r requirements.txt
```

Put the three M5 csv files in `data/` (see `data/README.md`).

## Reproduce

```bash
sh scripts/run_all.sh
```

This runs every experiment in the paper. It takes several hours on two CPU cores; NSGA-II runs dominate the time. To run only one store:

```bash
sh scripts/run_store.sh TX_1
```

## Scripts

| Script | Purpose | Paper |
|---|---|---|
| `src/prep.py` | Data preparation, SBC classes, features | Sec. 2.2–2.3 |
| `src/forecast.py` | Base forecasters on rolling windows A/B/C | Sec. 2.4 |
| `src/stack_eval.py` | Class-conditional stacking, NB and Gaussian uncertainty, forecast metrics | Sec. 2.5–2.6, 3.2–3.3 |
| `src/sim_opt.py` | Lost-sales simulator and NSGA-II policy optimization | Sec. 2.7–2.8 |
| `src/analyze.py` | Hypervolume, matched-fill costs, TOPSIS selection | Sec. 3.4 |
| `src/ablation.py`, `src/fixed_policy.py` | Ablation study and significance tests | Sec. 3.5 |
| `src/figs.py` | Figures 1–14 | — |
| `src/sens3.py` | Lead-time, ordering-cost and holding-rate sensitivity (3 runs) | Sec. 3.6, 3.9 |
| `src/stores.py` | Cross-store results and paired tests | Sec. 3.7 |
| `src/wang_baseline.py`, `src/wang3.py` | Wang-style forecast-combination baseline | Sec. 3.8 |
| `src/robust.py` | Margin-based lost-sales totals | Sec. 3.9 |
| `src/fig15.py` | Figure 15 | Sec. 3.7–3.8 |

Command-line arguments of `sim_opt.py`:

```
OUT  L  K  TAG  SEEDS  [METHODS]  [HOLDING_RATE]
```

For example, `python3 src/sim_opt.py out 2 1.0 base 1,2,3`.

## Citation

Please cite the paper once it is published. Citation details will be added here.

## License

MIT (see `LICENSE`). The M5 data are subject to the Kaggle competition rules and are not included.
