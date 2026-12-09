#!/bin/bash
# sampling_grid.sh: TARE (mpr+memrss-w, one profiling run) on the default costed cluster (as sens_lisa.sh's base: load
# 0.8, reclaim truth, native costs, seeds 0-2, estimate offsets 0-2), its curve from the profiling run's monitor
# resampled to a coarser interval (RESIZE_PROF_INTERVAL). The margin is recalibrated on the resampled curves, as a
# deployment at that interval would. The peak, Site Runtime and look-back rows are those of tare/sens/base_0.
#   tare/sampling/<interval>/prof_o{0,1,2}.csv     interval: 0.005 (the 5 ms trace binned by time: the control for
#                                                 the binning), 0.01, 0.05, 0.5, spw15 (15 samples per window)
set -u
V=${V:-$HOME/memprint-data/2026-12-08-v9}; PY=$HOME/environments/memfp/bin/python
export RESIZE_ROOT=$V RESIZE_EST_RUNS=$V/memrss/runs RESIZE_MONITOR_RUNS=$V/rsstrim/runs_thread
cd $HOME/MemPrint/analysis
RC="$PY -m memprint.sched.resize_cluster --truths reclaim --overheads native --loads 0.8 --procs 3"
L=$(mktemp)
for iv in ${INTERVALS:-0.005 0.01 0.05 0.5 spw15}; do
    O=$V/tare/sampling/$iv; mkdir -p $O
    for o in 0 1 2; do
        echo "cd $PWD; env RESIZE_PROF_INTERVAL=$iv RESIZE_EST_OFFSET=$o RESIZE_PROF_RUNS=$V/tare/prof $RC --policies mpr+memrss-w --out $O/prof_o$o.csv > $O/prof_o$o.log 2>&1" >> $L
    done
done
if [[ -n ${DRY:-} ]]; then cat $L; else xargs -P ${PAR:-5} -I{} bash -c '{}' < $L; fi
rm -f $L
echo all-done
