#!/bin/bash
# tare_cluster.sh: the TARE paper's cluster rows under the reclaim truth (MemRSS + libmpr), from the MemRSS cluster
# runs (memrss_cluster.sh) at every load 0.4 to 1.2, seeds 0-2:
#   grid_none.csv           cost-free: the ladder (request, mpr, memrss-w, mpr+memrss-w, the exact curves) and
#                           dynamic provisioning on both builds, oracle (zacarias) and look-back (zacarias-past)
#   grid_native.csv         the same with native costs and MemRSS's lifecycle, the monitored run charged the
#                           monitor thread (RESIZE_LIFECYCLE=monitor)
#   grid_native_lc.csv      MemRSS rows only, the lifecycle with the monitored run at libmpr's runtime ratio alone
#                           (RESIZE_LIFECYCLE=1)
#   grid_native_nolc.csv    MemRSS rows only, native costs without the lifecycle (one profiling run, as before)
#   scripts/tare_cluster.sh [grid|cxl|all]
set -eu
STEP=${1:-all}
D=${D:-$HOME/memprint-data/2026-12-07-tare}
PY=${PY:-$HOME/environments/memfp/bin/python}
mkdir -p "$D"
cd "$HOME/MemPrint/analysis"
export RESIZE_EST_RUNS=${RESIZE_EST_RUNS:-$HOME/memprint-data/2026-11-19-memrss-cluster/runs}   # (and RESIZE_ROOT,
# RESIZE_MONITOR_RUNS, CXLSIM from the caller: scripts/v9_rerun.sh)
LADDER="exact request mpr-exact mpr memrss-w mpr+memrss-w memrss mpr+memrss memrss-peak mpr+memrss-peak"
DYN="zacarias zacarias-past mpr+zacarias mpr+zacarias-past"
MEMRSS="memrss-w mpr+memrss-w memrss mpr+memrss memrss-peak mpr+memrss-peak"
RC="$PY -m memprint.sched.resize_cluster --truths reclaim"
if [[ $STEP == grid || $STEP == all ]]; then
    $RC --out "$D/grid_none.csv" --policies $LADDER $DYN
    RESIZE_LIFECYCLE=monitor $RC --out "$D/grid_native.csv" --policies $LADDER $DYN --overheads native
    RESIZE_LIFECYCLE=1 $RC --out "$D/grid_native_lc.csv" --policies $MEMRSS --overheads native
    $RC --out "$D/grid_native_nolc.csv" --policies $MEMRSS --overheads native
fi
if [[ $STEP == cxl || $STEP == all ]]; then
    PYTHONPATH=. OMP_NUM_THREADS=1 $PY ../paper_rss/cxl_sim.py tare "$D/grid_cxl.csv"
fi
echo all-done
