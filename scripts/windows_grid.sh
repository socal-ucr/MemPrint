#!/bin/bash
# windows_grid.sh: the -w curve's window count, calibrated like the margin. TARE (mpr+memrss-w, one profiling run) on
# the default costed cluster (reclaim truth, native costs; the margin recalibrated at each count) at loads 0.4-1.4
# and seeds 0-5, estimate offsets 0-2, for fixed counts and per-workload counts from the run length (sec<tau>: one
# window per tau seconds, clipped to 5-40); exact peak allocation (request) once, as the windows do not touch it.
#   tare/windows/<count>/prof_o{0,1,2}.csv, tare/windows/native.csv
set -u
V=${V:-$HOME/memprint-data/2026-12-08-v9}; PY=$HOME/environments/memfp/bin/python
export RESIZE_ROOT=$V RESIZE_EST_RUNS=$V/memrss/runs RESIZE_MONITOR_RUNS=$V/rsstrim/runs_thread
cd $HOME/MemPrint/analysis
LOADS="0.4 0.6 0.8 1.0 1.2 1.4"; SEEDS="0 1 2 3 4 5"
RC="$PY -m memprint.sched.resize_cluster --truths reclaim --overheads native --loads $LOADS --seeds $SEEDS --procs ${PROCS:-6}"
O=$V/tare/windows; mkdir -p $O
L=$(mktemp)
echo "cd $PWD; env RESIZE_LIFECYCLE=monitor $RC --policies request --out $O/native.csv > $O/native.log 2>&1" >> $L
for w in ${COUNTS:-10 15 20 25 30 40 sec0.05 sec0.1 sec0.2}; do
    mkdir -p $O/$w
    for o in 0 1 2; do
        echo "cd $PWD; env RESIZE_WINDOWS=$w RESIZE_EST_OFFSET=$o RESIZE_PROF_RUNS=$V/tare/prof $RC --policies mpr+memrss-w --out $O/$w/prof_o$o.csv > $O/$w/prof_o$o.log 2>&1" >> $L
    done
done
if [[ -n ${DRY:-} ]]; then cat $L; else xargs -P ${PAR:-5} -I{} bash -c '{}' < $L; fi
rm -f $L
echo all-done
