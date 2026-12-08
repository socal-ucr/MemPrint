#!/bin/bash
# v9_fix6.sh: the six corpus workloads whose profiled binaries the OS updated after their Pin profiles (glibc Nov 14,
# gcc Nov 21, sqlite Nov 28, python Dec 5), so that libmpr ignored their reservations ("is not the build its
# reservations were profiled on"): cc1, python, sqlite (their own binaries) and minife, miniVite, quicksilver (sites in
# libc.so.6), and miniVite's pass build (libc sites). Placement plans carry no build-id, so python's (libpython) and
# cc1's, sqlite's and minife's (libc) plans would land on the wrong code: profiled again too.
#   STEPS (default "wait pin fit refs rerun final"):
#     wait   until scripts/v9_rerun.sh's program parts are done ($V/done.txt has cxl)
#     pin    Pin -sites profiles of every input of the six (tool-sites4.so, as corpus_sites_v3.sh) and of the miniVite
#            pass build (tool-sites6.so, capacities), PIN_JOBS (default 10) at a time -> $V/sites6/<prog>-<input>
#     fit    memprint.sites: own (largest input) and held-out (the other inputs) -> $V/res6/runs/{corpus/<prog>,minivite-v4}
#     refs   python's mprshim chunk profiles (run_refs.sh, small and large input) and its run_lplace.sh plans
#            -> $V/refs/prof_{small,large}, $V/lplace/lplans_{xfer,same} (the other programs' profiles linked)
#     rerun  v9_rerun.sh's parts for these workloads with the new reservations: table3, nprof, scale, thread, memrss,
#            cxlsim (mprshim profiles and plans again for the six), lplace (python)
#     final  v9_rerun.sh's summary and sim parts
set -u
R=$HOME/memprint-data/2026-10-12-resize; C=$HOME/memprint-data/2026-10-11-sched/corpus
V=${V:-$HOME/memprint-data/2026-12-08-v9}; S6=$V/res6
PY=$HOME/environments/memfp/bin/python
PIN=/home/nmust004/memory_estimator/pin/pin-3.30-98830-g1d7b601b3-gcc-linux/pin
MPI=/home/nmust004/spack/opt/spack/linux-centos7-haswell/gcc-4.8.5/openmpi-5.0.5-hwdt6fs2qm5ybyrq4u73lbgdv6utoz6x/bin
AFF="cc1 python sqlite minife miniVite quicksilver"
STEPS=" ${STEPS:-wait pin fit refs rerun final} "
on() { [[ $STEPS == *" $1 "* ]]; }
log() { echo "$1 $(date +%F_%T)" >> $V/fix6_done.txt; }

if on wait; then
    until grep -q "^cxl" $V/done.txt; do sleep 30; done
    sleep 60   # (the chain is stopped after cxl, before its summary and sim)
    # v9_rerun.sh with the subset overrides, written aside while the chain ran (bash reads a running script as it goes)
    [[ -f $HOME/MemPrint/scripts/v9_rerun.sh.new ]] && mv $HOME/MemPrint/scripts/v9_rerun.sh.new $HOME/MemPrint/scripts/v9_rerun.sh
    log wait
fi

if on pin; then
    mkdir -p $V/sites6
    : > $V/sites6/jobs.txt
    for p in $AFF; do
        awk -v p=$p '$1 == p' $C/list.txt | while read -r prog input threads cwd cmd; do
            stdin=/dev/null
            echo "$prog-$input|$threads|$cwd|$stdin|tool-sites4.so|$cmd" >> $V/sites6/jobs.txt
        done
    done
    for n in 8192 16384 32768; do
        echo "mv4-$n|4|/|/dev/null|tool-sites6.so|$R/build/minivite-v4/miniVite -n $n" >> $V/sites6/jobs.txt
    done
    job() {
        IFS='|' read -r name threads cwd stdin tool cmd <<< "$1"
        read -r -a args <<< "$cmd"; for k in "${!args[@]}"; do [[ ${args[k]} == EMPTY ]] && args[k]=""; done
        rm -rf $V/sites6/$name
        (cd "$cwd" && PATH=$MPI:$PATH OMP_NUM_THREADS=$threads OMP_WAIT_POLICY=passive MPR_RESERVATIONS=/dev/null MPR_STACKS=0 \
            /usr/bin/time -f "%e %M" -o $V/sites6/$name.time $PIN -t $R/$tool -mode splitter -intervals 1000 -bins 1 \
            -track_frees 1 -sites 1 -outdir $V/sites6/$name -name $name -- "${args[@]}" < $stdin > /dev/null 2> $V/sites6/$name.err)
        echo "$name $? $(tail -1 $V/sites6/$name.time)" >> $V/sites6/done.txt
    }
    export -f job; export V R PIN MPI
    # the longest first
    sort -t'|' -k1,1 $V/sites6/jobs.txt | awk -F'|' '{o = ($1 ~ /minife-80|python-1$|quicksilver-100000|miniVite-32768|mv4-32768|cc1-large/) ? 0 : 1; print o "|" $0}' \
        | sort -t'|' -k1,1n | cut -d'|' -f2- | tr '\n' '\0' | xargs -0 -P ${PIN_JOBS:-10} -I{} bash -c 'job "$@"' _ {}
    log pin
fi

if on fit; then
    cd $HOME/MemPrint/analysis
    for p in $AFF; do
        mapfile -t ins < <(awk -v p=$p '$1 == p {print $2}' $C/list.txt)
        O=$S6/runs/corpus/$p; mkdir -p $O
        $PY -m memprint.sites $V/sites6/$p-${ins[-1]} -o $O/res-self.txt > $O/fit-self.log 2>&1
        held=(); for i in "${ins[@]:0:${#ins[@]}-1}"; do held+=("$V/sites6/$p-$i"); done
        $PY -m memprint.sites "${held[@]}" -o $O/res-heldout.txt > $O/fit-heldout.log 2>&1
    done
    O=$S6/runs/minivite-v4; mkdir -p $O
    $PY -m memprint.sites $V/sites6/mv4-32768 -o $O/res-self.txt > $O/fit-self.log 2>&1
    $PY -m memprint.sites $V/sites6/mv4-8192 $V/sites6/mv4-16384 -o $O/res-heldout.txt > $O/fit-heldout.log 2>&1
    log fit
fi

if on refs; then   # python's lplace plans: run_refs.sh chunks at its small (0.02 s windows) and large input
    old=$HOME/memprint-data/2026-11-07-refs
    OUT=$V/refs/new_small PROGS='^python 0.25 ' RUNS=chunks REPS=1 CWIN=0.02 $HOME/MemPrint/paper_rss/run_refs.sh
    OUT=$V/refs/new_large PROGS='^python 1 ' RUNS=chunks REPS=1 CWIN=0.1 $HOME/MemPrint/paper_rss/run_refs.sh
    for s in small large; do
        P=$V/refs/prof_$s; rm -rf $P; mkdir -p $P/runs; cp $old/prof_$s/list.txt $P/
        for d in $old/prof_$s/runs/*; do b=$(basename $d); [[ $b == python ]] || ln -s $d $P/runs/$b; done
        ln -s $V/refs/new_$s/runs/python $P/runs/python
    done
    for x in xfer:small same:large; do
        d=$V/lplace/lplans_${x%%:*}; rm -rf $d   # (a symlink to the old plans, or an earlier attempt)
        $PY $HOME/MemPrint/paper_rss/place_lplans.py $V/refs/prof_${x#*:} $d > $V/lplace/lplans_${x%%:*}.log 2>&1
    done
    log refs
fi

if on rerun; then
    CORPUS="$AFF" LLM="" MV_RUN=1 NPROF_PROGS="$AFF" NPROF_LLM=0 NAMES="cc1 python sqlite minife quicksilver minivite" \
        RES_SRC=$S6 CXL_STEPS="prof plans runs" CXL_ONLY="^(cc1|python|sqlite|minife|miniVite|quicksilver)\$" \
        LPLACE_ONLY='^python$' PARTS="table3 nprof scale thread memrss cxlsim lplace" $HOME/MemPrint/scripts/v9_rerun.sh
    log rerun
fi

if on final; then
    PARTS="summary sim" $HOME/MemPrint/scripts/v9_rerun.sh
    log final
fi
echo all-done
