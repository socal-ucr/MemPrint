#!/bin/bash
# v9_tail.sh: v9_rerun.sh's lplace (all but python, which v9_fix6.sh reruns on its new plans), combo and cxl parts,
# which the chain's stop after cxlsim skipped; after v9_fix6.sh's final step so their timings run on a quiet machine.
V=$HOME/memprint-data/2026-12-08-v9
until grep -q "^final" $V/fix6_done.txt 2>/dev/null; do sleep 60; done
LPLACE_ONLY='^(gap-bfs|gap-cc|gap-pr|gap-sssp|lua)$' PARTS="lplace combo cxl" $HOME/MemPrint/scripts/v9_rerun.sh
echo "tail $(date +%F_%T)" >> $V/fix6_done.txt
