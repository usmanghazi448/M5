#!/bin/sh
# Reproduces every result in the paper. Run from the repository root.
# Expects the M5 files in data/ (see data/README.md). Total runtime: several hours on 2 CPU cores.
set -e
mkdir -p out fig

# 1. Main store CA_1: data, forecasts, hybrid + uncertainty, optimisation (3 seeds), analysis and figures
python3 src/prep.py data out CA_1
python3 src/forecast.py out
python3 src/stack_eval.py out
python3 src/sim_opt.py out 2 1.0 base 1,2,3
python3 src/analyze.py out fig base

# 2. Ablation (global hybrid weights, fixed policies) and remaining figures
python3 src/ablation.py out
python3 src/sim_opt.py out/abl 2 1.0 abl 1,2,3 "Global-Hybrid-NB-MOO"
python3 src/fixed_policy.py out
python3 src/figs.py out fig

# 3. Sensitivity: lead time, ordering cost, holding rate (seed 1 file + seeds 2-3 file per scenario)
for SD in 1 2,3; do
  T=$( [ "$SD" = 1 ] && echo "" || echo s )
  python3 src/sim_opt.py out 1 1.0 L1$T  $SD "Gauss-MOO|LGB-NB-MOO|Proposed (Hybrid-NB-MOO)"
  python3 src/sim_opt.py out 4 1.0 L4$T  $SD "Gauss-MOO|LGB-NB-MOO|Proposed (Hybrid-NB-MOO)"
  python3 src/sim_opt.py out 2 0.5 K05$T $SD "Gauss-MOO|LGB-NB-MOO|Proposed (Hybrid-NB-MOO)"
  python3 src/sim_opt.py out 2 2.0 K2$T  $SD "Gauss-MOO|LGB-NB-MOO|Proposed (Hybrid-NB-MOO)"
  python3 src/sim_opt.py out 2 1.0 H15$T $SD "Gauss-MOO|LGB-NB-MOO|Proposed (Hybrid-NB-MOO)" 0.15
  python3 src/sim_opt.py out 2 1.0 H35$T $SD "Gauss-MOO|LGB-NB-MOO|Proposed (Hybrid-NB-MOO)" 0.35
done
python3 src/sens3.py

# 4. Other stores
sh scripts/run_store.sh TX_1
sh scripts/run_store.sh WI_1
python3 src/stores.py

# 5. Wang-style forecast-combination baseline (3 runs on CA_1, 1 run on TX_1 and WI_1)
for SD in 1 2 3; do python3 src/wang_baseline.py out $SD; done
python3 src/wang_baseline.py out_TX_1 1
python3 src/wang_baseline.py out_WI_1 1
python3 src/wang3.py

# 6. Margin-based lost-sales totals and Figure 15
python3 src/robust.py out
python3 src/fig15.py
echo "All results in out*/ and figures in fig/"
