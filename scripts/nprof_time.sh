#!/bin/bash
# nprof_time.sh: the native profiling run's cost on a like-for-like clock. runs/nprof's profile-<rep>.time is
# /usr/bin/time around the program alone, but its base runs' seconds are resize_eval.sh's wall clock around the Python
# RSS sampler (about +0.07 s), so short programs (atax, NPB MG) looked faster when profiled. Here both are timed the
# same way (ns wall clock around the bare command), interleaved, REPS (default 5) times each, as v9_rerun.sh's nprof
# part runs them (libmpr-v9, MPR_STACKS=0, the largest input) -> $V/runs/nprof_time.txt: name rep glibc_s prof_s
set -u
R=$HOME/memprint-data/2026-10-12-resize; C=$HOME/memprint-data/2026-10-11-sched/corpus
V=${V:-$HOME/memprint-data/2026-12-08-v9}; L=$R/libmpr-v9.so; REPS=${REPS:-5}
export PATH=/home/nmust004/spack/opt/spack/linux-centos7-haswell/gcc-4.8.5/openmpi-5.0.5-hwdt6fs2qm5ybyrq4u73lbgdv6utoz6x/bin:$PATH
export OMP_WAIT_POLICY=passive MPR_STACKS=0
T=$(mktemp -d); OUT=$V/runs/nprof_time.txt; : > $OUT
now() { date +%s%N; }
one() { # name cwd stdin threads cmd...
    local name=$1 cwd=$2 stdin=$3; export OMP_NUM_THREADS=$4; shift 4
    for rep in $(seq 1 $REPS); do
        a=$(now); (cd "$cwd" && "$@" < "$stdin" > /dev/null 2>&1); b=$(now)
        rm -rf $T/p; (cd "$cwd" && env LD_PRELOAD=$L MPR_PROFILE=$T/p "$@" < "$stdin" > /dev/null 2>&1); c=$(now)
        echo "$name $rep $(echo "scale=4; ($b - $a) / 10^9" | bc) $(echo "scale=4; ($c - $b) / 10^9" | bc)" >> $OUT
    done
}
for prog in $(awk '{print $1}' $C/list.txt | uniq); do
    mapfile -t lines < <(awk -v p=$prog '$1 == p && !($1 == "npb-mg" && $2 == "A")' $C/list.txt)
    read -r _ input threads cwd cmd <<< "${lines[-1]}"
    read -r -a args <<< "$cmd"; for k in "${!args[@]}"; do [[ ${args[k]} == EMPTY ]] && args[k]=""; done
    stdin=/dev/null
    [[ $prog == darknet ]] && stdin=/home/nmust004/memprint-data/2026-10-0x-memory_estimator/win/cand/images.txt
    one $prog "$cwd" $stdin $threads "${args[@]}"
done
one llamacpp-135m-n32 / /dev/null 4 $R/ml/llamacpp_gen.sh 135m 32 0 1
one llamacpp-360m-n64 / /dev/null 4 $R/ml/llamacpp_gen.sh 360m 64 0 1
for m in 15M 42M 110M; do one llama2c-$m / /dev/null 1 $R/ml/llama2c_gen.sh $m 128 1; done
rm -rf $T
echo all-done
