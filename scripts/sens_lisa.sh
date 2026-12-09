#!/bin/bash
# sens_lisa.sh: SIGMETRICS sensitivity of the cluster gain and the ladder on the Lisa trace (v9 root, reclaim truth,
# native costs with the like-for-like profiling slowdowns, load 0.8, seeds 0-2; TARE = mpr+memrss-w with one
# profiling run, RESIZE_PROF_RUNS, at estimate offsets 0-2; the rows without MemRSS do not depend on the offset and
# run at offset 0 only). One knob at a time around the default (32 nodes x 128 GB, 1 TB pool, beta 0.5, 20 windows,
# free bytes reclaimed at once):
#   sens/<knob>_<value>/{native,prof_o0,prof_o1,prof_o2}.csv
#   lisa/l<local>/{native,est_o<o>,prof_o<o>}.csv   (RESIZE_TRACE=lisa: Lisa cluster, pool = 32 x local / 4)
#   scripts/sens_lisa.sh [sens|lisa|all]
set -u
STEP=${1:-all}
V=${V:-$HOME/memprint-data/2026-12-08-v9}; PY=$HOME/environments/memfp/bin/python
export RESIZE_ROOT=$V RESIZE_EST_RUNS=$V/memrss/runs RESIZE_MONITOR_RUNS=$V/rsstrim/runs_thread
cd $HOME/MemPrint/analysis
RC="$PY -m memprint.sched.resize_cluster --truths reclaim --overheads native --loads 0.8 --procs 3"
NATIVE="request mpr mpr+zacarias-past"
L=$(mktemp)
if [[ $STEP == sens || $STEP == all ]]; then
    # knob value env args
    while read -r knob val env args; do
        O=$V/tare/sens/${knob}_$val; mkdir -p $O
        [[ $env == - ]] && env=""; [[ $args == - ]] && args=""; args=${args//_/ }
        echo "cd $PWD; env $env RESIZE_LIFECYCLE=monitor $RC $args --policies $NATIVE --out $O/native.csv > $O/native.log 2>&1" >> $L
        for o in 0 1 2; do
            echo "cd $PWD; env $env RESIZE_EST_OFFSET=$o RESIZE_PROF_RUNS=$V/tare/prof $RC $args --policies mpr+memrss-w --out $O/prof_o$o.csv > $O/prof_o$o.log 2>&1" >> $L
        done
    done <<'EOF'
base 0 - -
pool 0 - --pool_0
pool 512 - --pool_512
pool 2048 - --pool_2048
beta 0.25 - --beta_0.25
beta 1 - --beta_1.0
local 64 - --locals_64
local 256 - --locals_256
windows 10 RESIZE_WINDOWS=10 -
windows 40 RESIZE_WINDOWS=40 -
delay 1 RESIZE_RECLAIM_DELAY=1 -
delay 10 RESIZE_RECLAIM_DELAY=10 -
delay 60 RESIZE_RECLAIM_DELAY=60 -
EOF
fi
if [[ $STEP == lisa || $STEP == all ]]; then
    for l in 32 16; do
        O=$V/tare/lisa/l$l; mkdir -p $O
        echo "cd $PWD; env RESIZE_TRACE=lisa RESIZE_LIFECYCLE=monitor $RC --locals $l --policies $NATIVE exact mpr-exact --out $O/native.csv > $O/native.log 2>&1" >> $L
        for o in 0 1 2; do
            echo "cd $PWD; env RESIZE_TRACE=lisa RESIZE_EST_OFFSET=$o RESIZE_LIFECYCLE=monitor $RC --locals $l --policies memrss-w --out $O/est_o$o.csv > $O/est_o$o.log 2>&1" >> $L
            echo "cd $PWD; env RESIZE_TRACE=lisa RESIZE_EST_OFFSET=$o RESIZE_PROF_RUNS=$V/tare/prof $RC --locals $l --policies mpr+memrss-w --out $O/prof_o$o.csv > $O/prof_o$o.log 2>&1" >> $L
        done
    done
fi
if [[ $STEP == own ]]; then
    while read -r knob val args; do
        O=$V/tare/sens_own/${knob}_$val; mkdir -p $O; args=${args//_/ }
        echo "cd $PWD; env RESIZE_LOAD_REF=own RESIZE_LIFECYCLE=monitor $RC $args --policies $NATIVE --out $O/native.csv > $O/native.log 2>&1" >> $L
        for o in 0 1 2; do
            echo "cd $PWD; env RESIZE_LOAD_REF=own RESIZE_EST_OFFSET=$o RESIZE_PROF_RUNS=$V/tare/prof $RC $args --policies mpr+memrss-w --out $O/prof_o$o.csv > $O/prof_o$o.log 2>&1" >> $L
        done
    done <<'EOF2'
base 0 --pool_1024
pool 0 --pool_0
pool 512 --pool_512
pool 2048 --pool_2048
local 64 --locals_64
local 256 --locals_256
EOF2
fi
if [[ $STEP == lisa9 ]]; then
    S="--seeds 3 4 5 6 7 8"; RC6="${RC/--procs 3/--procs 6}"
    for l in 32 16; do
        O=$V/tare/lisa/l$l
        echo "cd $PWD; env RESIZE_TRACE=lisa RESIZE_LIFECYCLE=monitor $RC6 $S --locals $l --policies $NATIVE exact mpr-exact --out $O/s38_native.csv > $O/s38_native.log 2>&1" >> $L
        for o in 0 1 2; do
            echo "cd $PWD; env RESIZE_TRACE=lisa RESIZE_EST_OFFSET=$o RESIZE_LIFECYCLE=monitor $RC6 $S --locals $l --policies memrss-w --out $O/s38_est_o$o.csv > $O/s38_est_o$o.log 2>&1" >> $L
            echo "cd $PWD; env RESIZE_TRACE=lisa RESIZE_EST_OFFSET=$o RESIZE_PROF_RUNS=$V/tare/prof $RC6 $S --locals $l --policies mpr+memrss-w --out $O/s38_prof_o$o.csv > $O/s38_prof_o$o.log 2>&1" >> $L
        done
    done
fi
cat $L > $V/tare/sens_lisa_tasks_$STEP.txt
[[ ${DRY:-0} == 1 ]] && { cat $L; exit; }
xargs -P ${PAR:-10} -I{} bash -c {} < $L
rm -f $L
echo all-done
# (appended) STEP own: the capacity knobs again with the offered load against each cluster's own memory
# (RESIZE_LOAD_REF=own) -> sens_own/<knob>_<value>; STEP lisa9: the Lisa ladder at seeds 3-8 -> lisa/l<local>/s38_*
