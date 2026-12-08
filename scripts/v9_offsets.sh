#!/bin/bash
# v9_offsets.sh: the TARE grids again at MemRSS estimate offsets 1 and 2 (RESIZE_EST_OFFSET; offset 0 is
# v9_rerun.sh's sim part). The truth runs (Table III's) and the monitored runs are independent sets of three, so which
# monitored run estimates which truth run is arbitrary, and TARE's throughput moves by up to 1.5 jobs/h with it:
# report the mean over offsets 0-2. -> $V/tare/off<o>/{grid_*.csv} and $V/tare/off<o>/grid_cxl{,_prof}.csv
set -u
V=${V:-$HOME/memprint-data/2026-12-08-v9}; PY=$HOME/environments/memfp/bin/python
until grep -q "^asim" $V/todo_done.txt 2>/dev/null; do sleep 60; done   # (after v9_todo.sh's timed runs)
export RESIZE_ROOT=$V RESIZE_EST_RUNS=$V/memrss/runs RESIZE_MONITOR_RUNS=$V/rsstrim/runs_thread CXLSIM=$V/cxlsim
P="mpr+memrss-w mpr+memrss mpr+memrss-peak"
for o in 1 2; do
    export RESIZE_EST_OFFSET=$o; O=$V/tare/off$o; mkdir -p $O
    D=$O $HOME/MemPrint/scripts/tare_cluster.sh all > $O/tare_cluster.log 2>&1
    cd $HOME/MemPrint/analysis
    RESIZE_PROF_RUNS=$V/tare/prof $PY -m memprint.sched.resize_cluster --truths reclaim --out $O/grid_prof_none.csv --policies $P
    RESIZE_PROF_RUNS=$V/tare/prof $PY -m memprint.sched.resize_cluster --truths reclaim --out $O/grid_prof_native.csv \
        --policies $P --overheads native
    RESIZE_PROF_RUNS=$V/tare/prof PYTHONPATH=. OMP_NUM_THREADS=1 $PY ../paper_rss/cxl_sim.py tare $O/grid_cxl_prof.csv
    echo "off$o $(date +%F_%T)" >> $V/todo_done.txt
done
# offset 0 of the one-run CXL grid is $V/tare/grid_cxl_prof.csv (run by hand, 2026-12-08)
echo all-done
