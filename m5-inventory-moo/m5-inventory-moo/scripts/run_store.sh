#!/bin/sh
# full pipeline for one store: $1 = store id
S=$1; O=out_$S
mkdir -p $O fig_$S
python3 src/prep.py data $O $S && python3 src/forecast.py $O && python3 src/stack_eval.py $O > $O/stack.log 2>&1 && \
python3 src/sim_opt.py $O 2 1.0 base 1,2,3 "Gauss-MOO|TSB-NB-MOO|LGB-NB-MOO|Proposed (Hybrid-NB-MOO)" && \
python3 src/analyze.py $O fig_$S base > $O/analyze.log 2>&1
echo "DONE $S"
