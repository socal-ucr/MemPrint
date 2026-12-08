#!/bin/bash
# tare_runs.sh: the TARE paper's program runs, into $D (default ~/memprint-data/2026-12-07-tare)
#   scale  the cost of under-prediction: darknet, miniVite (pass build) and the six LLM configurations with their
#          own reservations times MPR_SCALE = 0.1, 0.25, 0.5, 1 (label s<scale>-<rep>) and glibc (base-<rep>),
#          3 runs each, with /usr/bin/time (<label>.time: seconds, max RSS KB, major and minor faults) and libmpr's
#          report (bytes resident beyond the commitment) -> scale/<workload>/
#   prof   the 29 workloads' profiling runs (libmpr's MPR_PROFILE, glibc build) with the monitor on and trimming off,
#          3 runs each (prof-<rep>.monitor.csv): MemRSS's curve from the profiling run, against the selftrim
#          curves of memrss_cluster.sh's runs -> prof/<workload>/
#   RES_ROOT: where the reservations are (runs/{corpus,ml,minivite-v4}/<name>/res-self.txt; default $R)
#   SCALE_ONLY: the scale step's workloads; PROF_LIBMPR: the prof step's libmpr (default v8, the selftrim runs');
#   LINKED_PRELOAD=1 (resize_eval.sh): miniVite's pass build with $LIBMPR preloaded over its linked libmpr
#   scripts/tare_runs.sh [scale|prof|all]
set -u
STEP=${1:-all}
R=$HOME/memprint-data/2026-10-12-resize; C=$HOME/memprint-data/2026-10-11-sched/corpus
D=${D:-$HOME/memprint-data/2026-12-07-tare}
export PATH=/home/nmust004/spack/opt/spack/linux-centos7-haswell/gcc-4.8.5/openmpi-5.0.5-hwdt6fs2qm5ybyrq4u73lbgdv6utoz6x/bin:$PATH OMP_WAIT_POLICY=passive
EVAL=$HOME/MemPrint/scripts/resize_eval.sh

spec_of() {   # workload -> sets S (its resize runs), spec, and OMP_NUM_THREADS, as trim_eval.sh
    local name=$1
    case $name in
      minivite) S=${RES_ROOT:-$R}/runs/minivite-v4; export OMP_NUM_THREADS=4
                spec="/ - Modularity, $R/build/minivite-v8/miniVite -n 32768" ;;
      llama2c-*) S=${RES_ROOT:-$R}/runs/ml/$name; spec="/ - . $R/ml/llama2c.sh ${name#llama2c-}" ;;
      llamacpp-*) S=${RES_ROOT:-$R}/runs/ml/$name; local tag=${name#llamacpp-}
                  spec="/ - . $R/ml/llamacpp.sh ${tag%-n*} ${tag##*-n}" ;;
      *) S=${RES_ROOT:-$R}/runs/corpus/$name
         mapfile -t lines < <(awk -v p="$name" '$1 == p && !($1 == "npb-mg" && $2 == "A")' $C/list.txt)
         read -r _ input threads cwd cmd <<< "${lines[-1]}"
         export OMP_NUM_THREADS=$threads
         local stdin=- pattern=ALL
         [[ $name == darknet ]] && stdin=/home/nmust004/memprint-data/2026-10-0x-memory_estimator/win/cand/images.txt
         spec="$cwd $stdin $pattern $cmd" ;;
    esac
}

if [[ $STEP == scale || $STEP == all ]]; then
    export LIBMPR=$R/libmpr-v9.so TIMEV=1
    for w in ${SCALE_ONLY:-darknet minivite llamacpp-135m-n32 llamacpp-135m-n128 llamacpp-360m-n64 llama2c-15M llama2c-42M llama2c-110M}; do
        spec_of $w
        O=$D/scale/$w; rm -rf "$O"; mkdir -p "$O"; cp "$S/res-self.txt" "$O/"
        for rep in 1 2 3; do
            if [[ $w == minivite ]]; then
                MPR_STACKS=0 $EVAL "$O" linked /dev/null "$spec" base-$rep   # glibc: no libmpr stacks
                for s in 0.1 0.25 0.5 1; do MPR_SCALE=$s $EVAL "$O" linked "$O/res-self.txt" "$spec" s$s-$rep; done
            else
                $EVAL "$O" base - "$spec" base-$rep
                for s in 0.1 0.25 0.5 1; do MPR_SCALE=$s $EVAL "$O" mprscaled "$O/res-self.txt" "$spec" s$s-$rep; done
            fi
        done
        echo "scale $w" >> "$D/runs_done.txt"
    done
fi

if [[ $STEP == prof || $STEP == all ]]; then
    unset TIMEV; export LIBMPR=${PROF_LIBMPR:-$R/libmpr-v8.so}   # the selftrim runs' libmpr
    names=$(cd "$R/runs/corpus" && ls -d */ | tr -d / | grep -vx miniVite; echo minivite; ls "$R/runs/ml")
    for w in $names; do
        OUT=$D/prof BUILDS=prof "$HOME/MemPrint/scripts/trim_eval.sh" "$w"
    done
    echo "prof all" >> "$D/runs_done.txt"
fi
echo all-done
