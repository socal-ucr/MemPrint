#!/bin/bash
# v9_rerun.sh: every libmpr run the TARE paper uses, again with libmpr-v9.so (8,192-byte reservation lines) and thread
# stacks on (MPR_STACKS unset: v9's default), into a new root $V that mirrors 2026-10-12-resize (the reruns as real
# directories, everything else as symlinks to the old root), so that paper_resize/make_figures.py --data $V and
# resize_cluster.py (RESIZE_ROOT=$V) read it unchanged. Reservation files are the old ones (fits of the same
# profiles; they do not depend on the runtime), except the native profiler's, which is profiled again.
#   PARTS (default: all, in this order):
#     setup     the root: symlinks, copies of the reservation files
#     table3    runs/corpus/<prog> (23 programs: base, self, heldout), runs/ml/<llm> (base, self, heldout, selfnz),
#               runs/minivite-v4 (pass build, v9 preloaded over its linked libmpr: none [stacks off: glibc], self,
#               heldout); 3 runs each, interleaved
#     ablation  runs/ml-v2/<llm>: the first profiles' reservations (base, self) on the same runtime
#     inputs    runs/inputs/<input> (base, mpr pooled, model: 21 x 3 x 3 = 189 runs) and runs/inputs-v2/<input> (param,
#               param1 for llama.cpp 135M; base and model copied from runs/inputs)
#     nprof     runs/nprof/<prog>: native profiling run x3 (timed; res-native.txt from the first), base, pin, native;
#               thread stacks OFF (the table compares reservations alone)
#     scale     tare/scale/minivite: under-prediction with v9 preloaded over the pass build
#     thread    rsstrim/runs_thread: trim_eval.sh's six builds with the monitor thread (MONITOR=1), for the monitored
#               run's slowdown
#     memrss    memrss/runs: trim + selftrim with MONITOR=1 MPR_TRIM=-1 (memrss_cluster.sh runs)
#     prof      tare/prof: the monitored profiling runs (one-profiling-run test)
#     cxlsim    cxlsim/: run_cxlsim.sh's runs with each workload's own reservations (RES=1), the old plans and bandwidth curve
#     lplace    lplace/place: run_lplace.sh (placement through libmpr, no reservations)
#     combo     combo/ (darknet), combo2/ (llama.cpp): run_combo.sh runs (reservations and placement)
#     cxl       cxl/: run_cxl.sh's darknet and llama.cpp rows (the other programs linked from 2026-11-08-cxl)
#     summary   runs/corpus/summary.csv, runs/nprof_summary.csv (and nprof_spread.csv), inputs summaries
#     sim       tare/: tare_cluster.sh grid and cxl, the one-profiling-run grids and tare_prof.py
#   Overrides, to rerun a subset (scripts/v9_fix6.sh): CORPUS, LLM (empty: none), MV_RUN (0: no miniVite pass build),
#   NPROF_PROGS, NPROF_LLM (0: none), NAMES (thread/memrss workloads), RES_SRC (root of the reservation files,
#   runs/{corpus,ml,minivite-v4,ml-v2}/<name>/res-*.txt; default the old root), CXL_ONLY/CXL_STEPS (run_cxlsim.sh
#   ONLY/STEPS), LPLACE_ONLY (run_lplace.sh ONLY)
#   scripts/v9_rerun.sh   (log: $V/rerun.log; parts done: $V/done.txt)
set -u
R=$HOME/memprint-data/2026-10-12-resize; C=$HOME/memprint-data/2026-10-11-sched/corpus
L=$HOME/memprint-data/2026-11-08-lplace
V=${V:-$HOME/memprint-data/2026-12-08-v9}
PY=$HOME/environments/memfp/bin/python
EVAL=$HOME/MemPrint/scripts/resize_eval.sh
export LIBMPR=$R/libmpr-v9.so OMP_WAIT_POLICY=passive LINKED_PRELOAD=1
export PATH=/home/nmust004/spack/opt/spack/linux-centos7-haswell/gcc-4.8.5/openmpi-5.0.5-hwdt6fs2qm5ybyrq4u73lbgdv6utoz6x/bin:$PATH
unset MPR_STACKS MPR_TRIM MONITOR TIMEV PERF_INSTR MPR_SCALE
PARTS=" ${PARTS:-setup table3 ablation inputs nprof scale thread memrss prof cxlsim lplace combo cxl summary sim} "
want() { [[ $PARTS == *" $1 "* ]]; }
done_() { echo "$1 $(date +%F_%T)" >> $V/done.txt; }
mkdir -p $V
LLM=${LLM-llamacpp-135m-n32 llamacpp-135m-n128 llamacpp-360m-n64 llama2c-15M llama2c-42M llama2c-110M}
RES_SRC=${RES_SRC:-$R}
llm_spec() { # name -> spec (as trim_eval.sh)
    case $1 in
      llama2c-*) echo "/ - . $R/ml/llama2c.sh ${1#llama2c-}" ;;
      llamacpp-*) local tag=${1#llamacpp-}; echo "/ - . $R/ml/llamacpp.sh ${tag%-n*} ${tag##*-n}" ;;
    esac
}
corpus_spec() { # prog -> spec and OMP_NUM_THREADS (as corpus_eval_v3.sh, the largest input)
    mapfile -t lines < <(awk -v p=$1 '$1 == p && !($1 == "npb-mg" && $2 == "A")' $C/list.txt)
    read -r _ input threads cwd cmd <<< "${lines[-1]}"
    export OMP_NUM_THREADS=$threads
    local stdin=- pattern=ALL
    [[ $1 == darknet ]] && stdin=/home/nmust004/memprint-data/2026-10-0x-memory_estimator/win/cand/images.txt
    case $1 in sqlite) pattern='^[0-9|]+$' ;; hpccg) pattern='Residual' ;; kripke) pattern='particle.count' ;;
               quicksilver) pattern='^NO_LINE_MATCHES$' ;; esac
    SPEC="$cwd $stdin $pattern $cmd"
}
CORPUS=${CORPUS:-$(cd $R/runs/corpus && ls -d */ | tr -d /)}
MV="/ - Modularity, $R/build/minivite-v4/miniVite -n 32768"

if want setup; then
    mkdir -p $V/runs
    for f in $R/*; do b=$(basename $f); [[ $b == runs ]] || ln -sfn $f $V/$b; done
    RERUN=" corpus ml ml-v2 minivite-v4 inputs inputs-v2 nprof nprof_summary.csv "
    for f in $R/runs/*; do b=$(basename $f); [[ $RERUN == *" $b "* ]] || ln -sfn $f $V/runs/$b; done
    mkdir -p $V/runs/inputs $V/runs/inputs-v2
    cp $R/runs/inputs/res-*.txt $V/runs/inputs/; cp $R/runs/inputs-v2/params.txt $V/runs/inputs-v2/
    done_ setup
fi

if want table3; then
    for p in $CORPUS; do
        O=$V/runs/corpus/$p; rm -rf $O; mkdir -p $O; cp $RES_SRC/runs/corpus/$p/{res-self.txt,res-heldout.txt,fit-*.log} $O/
        corpus_spec $p
        for rep in 1 2 3; do
            $EVAL $O base - "$SPEC" base-$rep
            $EVAL $O mpr $O/res-self.txt "$SPEC" self-$rep
            $EVAL $O mpr $O/res-heldout.txt "$SPEC" heldout-$rep
        done
    done
    unset OMP_NUM_THREADS
    for n in $LLM; do
        O=$V/runs/ml/$n; rm -rf $O; mkdir -p $O; cp $RES_SRC/runs/ml/$n/{res-self.txt,res-heldout.txt} $O/
        spec=$(llm_spec $n)
        for rep in 1 2 3; do
            $EVAL $O base - "$spec" base-$rep
            $EVAL $O mpr $O/res-self.txt "$spec" self-$rep
            $EVAL $O mpr $O/res-heldout.txt "$spec" heldout-$rep
            $EVAL $O mprnz $O/res-self.txt "$spec" selfnz-$rep
        done
    done
    O=$V/runs/minivite-v4; [[ ${MV_RUN:-1} == 1 ]] && { rm -rf $O; mkdir -p $O; cp $RES_SRC/runs/minivite-v4/{res-self.txt,res-heldout.txt} $O/; }
    [[ ${MV_RUN:-1} == 1 ]] && for rep in 1 2 3; do
        OMP_NUM_THREADS=4 MPR_STACKS=0 $EVAL $O linked /dev/null "$MV" none-$rep   # glibc: no libmpr stacks
        OMP_NUM_THREADS=4 $EVAL $O linked $O/res-self.txt "$MV" self-$rep
        OMP_NUM_THREADS=4 $EVAL $O linked $O/res-heldout.txt "$MV" heldout-$rep
    done
    done_ table3
fi

if want ablation; then
    for n in $LLM; do
        O=$V/runs/ml-v2/$n; rm -rf $O; mkdir -p $O; cp $R/runs/ml-v2/$n/res-self.txt $O/
        spec=$(llm_spec $n)
        for rep in 1 2 3; do
            $EVAL $O base - "$spec" base-$rep
            $EVAL $O mpr $O/res-self.txt "$spec" self-$rep
        done
    done
    done_ ablation
fi

if want inputs; then
    PROMPT_INPUTS=("lc-135m-p2 llamacpp 135m 32 0 2" "lc-135m-p3 llamacpp 135m 32 0 3" "lc-135m-longprompt llamacpp 135m 32 0 4"
        "lc-135m-n16 llamacpp 135m 16 0 1" "lc-135m-n256 llamacpp 135m 256 0 1" "lc-135m-n512 llamacpp 135m 512 0 1"
        "lc-135m-n1024 llamacpp 135m 1024 0 3" "lc-135m-c2048 llamacpp 135m 64 2048 1" "lc-135m-c4096 llamacpp 135m 64 4096 1"
        "lc-135m-sampled llamacpp 135m 128 0 1 0.8 7" "lc-360m-n256 llamacpp 360m 256 0 2" "lc-360m-c4096 llamacpp 360m 128 4096 4"
        "l2-15M-n32 llama2c 15M 32 2" "l2-15M-full llama2c 15M 256 3" "l2-15M-sampled llama2c 15M 128 1 0.8 7"
        "l2-42M-n64 llama2c 42M 64 2" "l2-42M-n512 llama2c 42M 512 4" "l2-42M-full llama2c 42M 1024 1"
        "l2-110M-n256 llama2c 110M 256 3" "l2-110M-sampled llama2c 110M 512 1 0.8 7" "l2-110M-full llama2c 110M 1024 4")
    for x in "${PROMPT_INPUTS[@]}"; do
        read -r name prog model args <<< "$x"
        O=$V/runs/inputs/$name P=$V/runs/inputs-v2/$name; rm -rf $O $P; mkdir -p $O $P
        w=$R/ml/llamacpp_gen.sh; [[ $prog == llama2c ]] && w=$R/ml/llama2c_gen.sh
        spec="/ - . $w $model $args"
        T=$(awk -v n=$name '$1 == n {split($2, a, "="); print a[2]}' $R/runs/inputs-v2/params.txt)
        for rep in 1 2 3; do   # interleaved
            $EVAL $O base - "$spec" base-$rep
            $EVAL $O mpr $V/runs/inputs/res-$prog.txt "$spec" mpr-$rep
            $EVAL $O mpr $V/runs/inputs/res-$prog-$model.txt "$spec" model-$rep
            MPR_PARAMS=tokens=$T $EVAL $P mpr $R/runs/inputs-param/res-$prog-$model.txt "$spec" param-$rep
            [[ $prog == llamacpp && $model == 135m ]] && \
                MPR_PARAMS=tokens=$T $EVAL $P mpr $R/runs/inputs-param/res1-llamacpp-135m.txt "$spec" param1-$rep
        done
        for f in $O/base-* $O/model-*; do cp $f $P/; done
        grep -E "^(base|model)-" $O/summary.txt >> $P/summary.txt
    done
    done_ inputs
fi

if want nprof; then   # nprof_eval.sh with v9, stacks off; the profiling run 3 times (its spread: atax's 0.63x)
    (
    export MPR_STACKS=0
    one() { # name pin-res "cwd stdin pattern cmd" threads
        local name=$1 pinres=$2 spec=$3; export OMP_NUM_THREADS=$4
        local O=$V/runs/nprof/$name; rm -rf $O; mkdir -p $O
        read -r cwd input pattern cmd <<< "$spec"; [[ $input == - ]] && input=/dev/null
        read -r -a args <<< "$cmd"; for k in "${!args[@]}"; do [[ ${args[k]} == EMPTY ]] && args[k]=""; done
        for rep in 1 2 3; do
            ( cd "$cwd" && /usr/bin/time -f "%e %M" -o $O/profile-$rep.time env LD_PRELOAD=$LIBMPR MPR_PROFILE=$O/prof-$rep \
                "${args[@]}" < "$input" > $O/profile-$rep.out 2> $O/profile-$rep.err )
        done
        ln -sfn prof-1 $O/prof; cp $O/profile-1.time $O/profile.time
        (cd $HOME/MemPrint/analysis && $PY -m memprint.sites $O/prof-1 -o $O/res-native.txt > $O/fit.log 2>&1)
        for rep in 1 2 3; do
            $EVAL $O base - "$spec" base-$rep
            $EVAL $O mpr $pinres "$spec" pin-$rep
            $EVAL $O mpr $O/res-native.txt "$spec" native-$rep
        done
    }
    for prog in ${NPROF_PROGS:-$(awk '{print $1}' $C/list.txt | uniq)}; do
        corpus_spec $prog
        one $prog $RES_SRC/runs/corpus/$prog/res-self.txt "$SPEC" $OMP_NUM_THREADS
    done
    [[ ${NPROF_LLM:-1} == 1 ]] || exit 0   # (the subshell)
    one llamacpp-135m-n32 $R/runs/inputs/res-llamacpp-135m.txt "/ - . $R/ml/llamacpp_gen.sh 135m 32 0 1" 4
    one llamacpp-360m-n64 $R/runs/inputs/res-llamacpp-360m.txt "/ - . $R/ml/llamacpp_gen.sh 360m 64 0 1" 4
    for m in 15M 42M 110M; do one llama2c-$m $R/runs/inputs/res-llama2c-$m.txt "/ - . $R/ml/llama2c_gen.sh $m 128 1" 1; done
    )
    done_ nprof
fi

if want scale; then
    D=$V/tare SCALE_ONLY=minivite RES_ROOT=$RES_SRC $HOME/MemPrint/scripts/tare_runs.sh scale
    done_ scale
fi

NAMES=${NAMES:-$(echo "$CORPUS" | grep -vx miniVite) minivite $LLM}
if want thread; then   # 2026-10-27-rsstrim runs_thread: the six builds, MPR_TRIM 0.1 from the monitor thread
    for w in $NAMES; do RES_ROOT=$RES_SRC MONITOR=1 OUT=$V/rsstrim/runs_thread $HOME/MemPrint/scripts/trim_eval.sh $w; done
    done_ thread
fi
if want memrss; then   # memrss_cluster.sh runs
    for w in $NAMES; do RES_ROOT=$RES_SRC OUT=$V/memrss/runs MONITOR=1 MPR_TRIM=-1 BUILDS="trim selftrim" $HOME/MemPrint/scripts/trim_eval.sh $w; done
    done_ memrss
fi
if want prof; then
    D=$V/tare PROF_LIBMPR=$LIBMPR $HOME/MemPrint/scripts/tare_runs.sh prof
    done_ prof
fi

if want cxlsim; then   # the old plans (glibc-build profiles), bandwidth curve and list; runs with reservations
    O=$V/cxlsim; mkdir -p $O; old=$HOME/memprint-data/2026-11-08-cxlsim
    [[ -d $O/lplans ]] || { cp -r $old/lplans $old/prof $O/; cp $old/bw.txt $O/; }
    D=$O LIB=$LIBMPR RES=1 RES_ROOT=$RES_SRC STEPS="${CXL_STEPS:-wrap runs}" ONLY=${CXL_ONLY:-} $HOME/MemPrint/paper_rss/run_cxlsim.sh
    done_ cxlsim
fi
if want lplace; then
    O=$V/lplace; mkdir -p $O; for t in same xfer; do [[ -e $O/lplans_$t ]] || ln -s $L/lplans_$t $O/lplans_$t; done
    D=$O LIB=$LIBMPR PLACE=place ONLY=${LPLACE_ONLY:-} $HOME/MemPrint/paper_rss/run_lplace.sh
    done_ lplace
fi
if want combo; then
    for c in combo:darknet combo2:llamacpp; do
        O=$V/${c%%:*}; rm -rf $O; mkdir -p $O; cp -r $L/${c%%:*}/{darknet.sh,llamacpp.sh,lplans,prof} $O/
        # (no LINKED_PRELOAD: run_combo.sh's wrapper preloads libmpr into the program alone, and its glibc runs none)
        D=$O LIB=$LIBMPR STEPS=runs ONLY="^${c#*:}\$" LINKED_PRELOAD=0 $HOME/MemPrint/paper_rss/run_combo.sh
    done
    done_ combo
fi
if want cxl; then
    O=$V/cxl; old=$HOME/memprint-data/2026-11-08-cxl; mkdir -p $O/runs
    D=$O LIB=$LIBMPR ONLY='^(darknet|llamacpp)$' $HOME/MemPrint/paper_rss/run_cxl.sh
    for p in $old/runs/*; do b=$(basename $p); [[ -e $O/runs/$b ]] || ln -s $p $O/runs/$b; done
    done_ cxl
fi

if want summary; then
    $PY $HOME/MemPrint/paper_rss/v9_summary.py $V
    done_ summary
fi

if want sim; then
    export RESIZE_ROOT=$V RESIZE_EST_RUNS=$V/memrss/runs RESIZE_MONITOR_RUNS=$V/rsstrim/runs_thread CXLSIM=$V/cxlsim
    D=$V/tare $HOME/MemPrint/scripts/tare_cluster.sh all
    cd $HOME/MemPrint/analysis
    P="mpr+memrss-w mpr+memrss mpr+memrss-peak"
    RESIZE_PROF_RUNS=$V/tare/prof $PY -m memprint.sched.resize_cluster --truths reclaim --out $V/tare/grid_prof_none.csv --policies $P
    RESIZE_PROF_RUNS=$V/tare/prof $PY -m memprint.sched.resize_cluster --truths reclaim --out $V/tare/grid_prof_native.csv \
        --policies $P --overheads native
    PYTHONPATH=. $PY ../paper_rss/tare_prof.py $V/tare/prof $V/tare/prof_compare.csv > $V/tare/prof_compare.txt
    $PY ../paper_rss/tare_scale.py $V/tare/scale $V/tare/scale_summary.csv > $V/tare/scale_summary.txt
    done_ sim
fi
echo all-done
