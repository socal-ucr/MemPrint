#!/bin/bash
# v9_todo.sh: the follow-ups to the libmpr-v9 rerun (paper_rss/data/tare/v9/RESULTS.md), one after another on a quiet
# machine, into $V (default ~/memprint-data/2026-12-08-v9); progress in $V/todo_done.txt.  STEPS (default all):
#   thp    GAP's "libmpr, no plan" ratio: gap-bfs and gap-pr plain, libmpr (MPR_NOTHP=1, as run_lplace.sh), and libmpr
#          with THP left on, interleaved, 5 times -> $V/thp/times.txt
#   cxl    run_cxl.sh for every program on v9 builds (libmpr-v9, v9 plans and combo files), one lat.txt -> $V/cxl2
#   align  memrss_instr.sh's runs again with libmpr-v9 and the v9 reservations (the 2026-11-25 runs had the six
#          stale ones) -> $V/align/runs
#   asim   the align grid on those runs, the estimate from run k+1 and from run k+2 (RESIZE_ALIGN_EST 1, 2)
#          -> $V/align/grid_align_e{1,2}.csv
set -u
R=$HOME/memprint-data/2026-10-12-resize; V=${V:-$HOME/memprint-data/2026-12-08-v9}
PY=$HOME/environments/memfp/bin/python; L9=$R/libmpr-v9.so
STEPS=" ${STEPS:-thp cxl align asim} "
on() { [[ $STEPS == *" $1 "* ]]; }
log() { echo "$1 $(date +%F_%T)" >> $V/todo_done.txt; }
NUMACTL=$(echo $HOME/spack/opt/spack/linux-broadwell/numactl-2.0.19-*/bin/numactl)

if on thp; then
    O=$V/thp; mkdir -p $O; : > $O/times.txt
    LIST=$HOME/memprint-data/2026-11-07-refs/prof_large/list.txt
    for rep in 1 2 3 4 5; do
        while read -r prog input threads cwd cmd; do
            [[ $prog == gap-bfs || $prog == gap-pr ]] || continue
            export OMP_NUM_THREADS=$threads OMP_WAIT_POLICY=passive; read -r -a args <<< "$cmd"
            for pol in plain libmpr libmpr_thp; do
                pre=()
                case $pol in libmpr) pre=(LD_PRELOAD=$L9 MPR_MIN=262144 MPR_NOTHP=1) ;;
                             libmpr_thp) pre=(LD_PRELOAD=$L9 MPR_MIN=262144) ;; esac
                (cd "$cwd" && /usr/bin/time -o $O/t -f "%e %M" $NUMACTL --cpunodebind=0 --membind=0 env "${pre[@]}" \
                    "${args[@]}" < /dev/null > /dev/null 2>&1)
                echo "$prog $rep $pol $(cat $O/t)" >> $O/times.txt
            done
        done < $LIST
    done
    log thp
fi

if on cxl; then
    D=$V/cxl2 LIB=$L9 PLACE_L=$V/cxl_L $HOME/MemPrint/paper_rss/run_cxl.sh > $V/cxl2.log 2>&1
    log cxl
fi

if on align; then
    D=$V/align LIBMPR=$L9 RES_ROOT=$V LINKED_PRELOAD=1 $HOME/MemPrint/scripts/memrss_instr.sh runs > $V/align.log 2>&1
    log align
fi

if on asim; then
    cd $HOME/MemPrint/analysis
    P="exact request mpr-exact mpr"
    for a in "" "-i1"; do for sh in "" "-w" "-d2"; do P="$P memrss$a$sh mpr+memrss$a$sh"; done; done
    for e in 1 2; do
        RESIZE_ROOT=$V RESIZE_ALIGN_RUNS=$V/align/runs RESIZE_ALIGN_EST=$e $PY -m memprint.sched.resize_cluster \
            --out $V/align/grid_align_e$e.csv --truths reclaim --policies $P memrss-peak mpr+memrss-peak \
            > $V/align/grid_align_e$e.log 2>&1 &
    done
    wait
    log asim
fi
echo all-done
