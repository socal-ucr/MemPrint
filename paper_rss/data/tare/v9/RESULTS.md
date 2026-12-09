# TARE paper: rerun with libmpr-v9 (2026-12-08)

Every libmpr run the TARE paper uses, again with `libmpr-v9.so` (byte-identical to `2026-11-08-lplace/libmpr-post3.so`,
SONAME `libmpr.so`) and thread stacks on (v9's default; no script exports `MPR_STACKS=0` except the glibc baselines
of miniVite's pass build, which links libmpr, and the native-profiler comparison, which keeps stacks off as before).
Raw data: `~/memprint-data/2026-12-08-v9` (a mirror of `2026-10-12-resize`; the reruns are real directories, the rest
symlinks). Old numbers: `2026-10-12-resize`, `2026-10-27-rsstrim`, `2026-11-08-{lplace,cxl}`, and `../` (2026-12-07).

Scripts: `scripts/v9_rerun.sh` (PARTS: setup table3 ablation inputs nprof scale thread memrss prof cxlsim lplace combo
cxl summary sim), `scripts/v9_fix6.sh`, `scripts/v9_tail.sh`, `paper_rss/v9_summary.py`. Tables:
`paper_resize/make_figures.py --data <root>`, `PLACE_L=<root> paper_rss/place_tables.py`, `paper_rss/cxl_model.py <dir>`.

## Two problems found and fixed during the rerun

1. **Stale reservations after OS updates.** The OS updated glibc (Nov 14), gcc (Nov 21), sqlite (Nov 28) and python
   (Dec 5) after their Pin profiles. libmpr checks each reservation file's build-id and ignored the reservations of
   cc1, python and sqlite (their own binaries) and of minife, miniVite, quicksilver and the miniVite pass build (sites
   in `libc.so.6`): "is not the build its reservations were profiled on". These programs were profiled again with Pin
   (`v9_fix6.sh`: 21 jobs, all exit 0) and fitted again (`res6/`); python's placement plans were rebuilt from new
   mprshim chunk profiles (placement plans carry no build-id). All v9 runs of these programs were redone with the new
   reservations; none logs the warning. **The same staleness affected the old (pre-v9) data:** the 2026-11-19 MemRSS
   cluster runs (cc1, minife, minivite, python, quicksilver), the 2026-11-25 align runs and the 2026-12-07 scale
   miniVite runs ran with these programs' reservations ignored.
2. **`LINKED_PRELOAD` leaked into run_combo.sh.** The first combo rerun preloaded v9 into the wrapper and sampler
   too, so the `.numa` files were empty and the glibc baseline had libmpr (535.3 MB instead of 534.7 MB). The combo
   part was rerun with `LINKED_PRELOAD=0` (110 runs, exit 0, NUMA files present, glibc 534.7 MB).

All other runs exit 0 with glibc's output.

## Table III: headline workloads (peak MB; own / held-out profile)

| workload | glibc commit | own commit old → v9 | held-out commit old → v9 | own RSS old → v9 | time (own) old → v9 |
|---|---|---|---|---|---|
| darknet AlexNet | 534.7 | 284.6 → 285.2 | 519.1 → 519.7 | 287.7 → 287.8 | 0.98 → 0.98 |
| miniVite 32768 (pass) | 46.2 | 26.5 → **18.3** | 32.2 → **24.0** | 27.0 → 27.2 | 1.02 → 1.04 |
| llama.cpp 135M, 32 tok | 404.5 | 56.9 → **23.4** | 61.4 → **27.8** | 176.2 → 176.0 | 0.93 → 0.92 |
| llama.cpp 135M, 128 tok | 404.5 | 59.1 → **25.6** | 59.2 → **25.6** | 178.4 → 178.4 | 0.96 → 0.95 |
| llama.cpp 360M, 64 tok | 560.5 | 58.9 → **25.4** | 61.6 → **28.1** | 420.0 → 419.9 | 0.90 → 0.88 |
| llama2.c 15M | 6.2 | 4.3 → 4.9 | 3.3 → 3.9 | 67.4 → 67.4 | 1.00 → 1.02 |
| llama2.c 42M | 36.2 | 6.8 → 7.4 | 21.6 → 22.1 | 175.9 → 175.7 | 1.01 → 1.01 |
| llama2.c 110M | 78.2 | 12.1 → 12.7 | 45.8 → 46.4 | 452.5 → 452.5 | 1.01 → 0.99 |

The llama2.c rows commit about +0.6 MB more: the libmpr thread stacks (single-threaded programs commit one stack's
worth). llama2.c's glibc RSS also changed (42M 201.0 → 177.2, 110M 514.6 → 454.9 MB): the glibc baseline, not libmpr.

Paper numbers (old → v9):
- llama.cpp commit reduction, own profile: 135M **85.9% → 94.2%** (404.5 → 23.4 MB); 360M **89.5% → 95.5%** (560.5 → 25.4 MB).
- llama.cpp RSS reduction: 135M 51.5% → 51.6%; 360M 44.1% → 44.1%.
- llama2.c 110M commit: 84.5% → 83.8% (78.2 → 12.7 MB); darknet 46.8% → 46.7%.
- Held-out on llama.cpp: at most 4.5 MB above own (unchanged).
- Run time relative to glibc, headline rows: 0.90–1.02 → **0.88–1.04**.

## The 23-program corpus

| | glibc | own | held-out |
|---|---|---|---|
| total peak commit (MB), old | 2,504 | 2,236 | 2,482 |
| total peak commit (MB), v9 | 2,504 | **2,201** | **2,457** |
| total peak RSS (MB), v9 | 2,292 | 2,292 | 2,292 |
| median commit / touched, old → v9 | 1.01 | 1.01 → 1.03 | 1.01 → 1.03 |
| time vs glibc (range), old | 1 | 0.95–1.07 | 0.86–1.07 |
| time vs glibc (range), v9 | 1 | **0.98–1.03** | **0.99–1.04** |

Own-profile commit saving: 10.7% → 12.1% of glibc's. The median ratio rises from the thread stacks' +0.58 MB on small programs.

## Runtime overhead (libmpr own profile / glibc, 30 workloads)

old 0.90–1.07 (mean 0.993) → **v9 0.88–1.03** (mean 0.996). The low end is llama.cpp 360M (0.884); the high end is sqlite (1.034).

## Ablation (effect of the refinements; first = the first libmpr, ml-v2 reservations, on v9)

| workload | glibc | first old → v9 | final old → v9 |
|---|---|---|---|
| llama.cpp 135M, 32 tok | 404.5 | 265.1 (34.5%) → 232.2 (42.6%) | 56.9 (85.9%) → 23.4 (94.2%) |
| llama.cpp 360M, 64 tok | 560.5 | 419.9 (25.1%) → 386.9 (31.0%) | 58.9 (89.5%) → 25.4 (95.5%) |
| llama2.c 42M | 36.2 | 32.8 (9.4%) → 32.9 (9.1%) | 6.8 (81.2%) → 7.4 (79.6%) |
| llama2.c 110M | 78.2 | 72.8 (6.9%) → 73.1 (6.5%) | 12.1 (84.5%) → 12.7 (83.8%) |
| miniVite (pass) | 34.0 → 34.2 | 26.1 → 26.1 | 26.5 → 18.3 |

Conclusion sentence "from a 34% to an 86% commit reduction on llama.cpp and from 7% to 85% on llama2.c" becomes
**"from 43% to 94% on llama.cpp and from 7% to 84% on llama2.c"** (or keep the first as 34% if "first" means the
first libmpr build, not the first profile on v9: the v9 first column runs v9 with the old profile).

## Unseen LLM inputs (21 inputs × 9 runs = 189 runs)

Outputs identical in every run. llama.cpp commit with the per-model reservation: 56.9 → **23.4 MB** (135M) and
58.9 → **25.4 MB** (360M) at every input; with the periodic (length-from-run) reservation, 23.3–46.7 MB (135M,
1,024 tokens highest) and 33.5 MB (360M). Time: per-model 0.87–1.06 → **0.82–1.07**; periodic 0.85–1.07 → **0.84–1.05**.
See `tables/inputs.tex`.

## Native profiler vs Pin (stacks off, 3 profiling runs each)

Totals: Pin reservations 2,386 → 2,388 MB, native 2,394 → 2,400 MB (glibc 3,589 → 3,590). Per-run spread of the
profiling run's time against the mean glibc run is in `nprof_spread.csv`. **atax:** all three profiling runs 0.07 s
(at `/usr/bin/time`'s 10 ms resolution) against glibc 0.112–0.134 s (mean 0.126): **0.56×** of the mean (0.52–0.63×
against the slowest and fastest glibc run). The paper's 0.63× is the fastest-glibc-run end of that range.
**sqlite** with native reservations now commits 78.0 MB, above glibc's 77.2 (Pin: 74.1); before, 74.3.

## Under-prediction (MPR_SCALE), miniVite pass build, 3 runs each

| scale | commit (MB) | beyond the commitment (MB) old → v9 | time | output |
|---|---|---|---|---|
| glibc | 36.3 | 0 | 1.00 | — |
| 0.1 | 13.1 | 13.0 → **14.5** | 1.01 | same |
| 0.25 | 16.2 | 4.9 → 4.9 | 1.03 | same |
| 0.5 | 15.0 | 3.3 → 3.3 | 1.02 | same |
| 1 | 18.3 | 0 → 0 | 1.01 | same |

(The old run's reservations were ignored, see above. The glibc baseline's commit was 27.9 MB in the old run and
36.3 MB in v9; both run the pass build with no reservations and `MPR_STACKS=0`, but the old run used the build's
linked libmpr and v9 preloads libmpr-v9 over it. Not investigated further.)

## Monitor-thread ratios (rsstrim runs_thread: run time with the monitor / glibc)

| | old min / mean / max | v9 min / mean / max |
|---|---|---|
| libmpr build (selftrim / base) | 0.87 / 1.034 / 1.24 | 0.93 / **1.049** / 1.29 |
| glibc build (trim / base) | 0.91 / 1.032 / 1.23 | 1.00 / **1.066** / 1.31 |

darknet is the high end in both (1.29 / 1.31); atax rises from 1.03 to 1.19.

## Cluster (DMSched-Sim, reclaim truth, load 0.8, mean of seeds 0–2)

| policy | jobs/h old → v9 | response (min) old → v9 | kills old → v9 |
|---|---|---|---|
| request | 21.5 → 21.5 | 1,883 → 1,889 | 0 → 0 |
| mpr | 25.2 → 25.0 | 1,268 → 1,327 | 0 → 0 |
| memrss-w | 22.9 → 21.8 | 1,509 → 1,707 | 220 → 319 |
| **mpr+memrss-w (TARE)** | **25.8 → 25.7** | **1,088 → 1,070** | **204 → 247** |
| TARE, costed lifecycle + monitor | 25.8 → 25.7 | 1,120 → 1,095 | 199 → 242 |
| TARE, costed lifecycle, libmpr ratio only | 25.8 → 25.8 | 1,093 → 1,091 | 199 → 242 |
| TARE, costed, no lifecycle | 25.7 → 25.6 | 1,095 → 1,094 | 200 → 245 |
| mpr+zacarias | 23.9 → 23.5 | 844 → 855 | 0 → 0 |
| mpr+zacarias-past | 24.8 → 24.2 | 677 → 742 | 0 → 0 |
| mpr+zacarias-past, costed | 24.6 → 23.4 | 785 → 899 | 0 → 0 |
| mpr-exact | 36.0 → 34.9 | 317 → 367 | 0 → 0 |

TARE over request: 1.20× → **1.195×** (still "20%"). TARE over mpr+zacarias-past (costed): 1.05× → 1.10×.

### One profiling run instead of three stages — the conclusion flips

| mpr+memrss-w, jobs/h | three-stage old → v9 | one profiling run old → v9 |
|---|---|---|
| load 0.6 | 25.5 → 25.6 | 23.8 → **27.0** |
| load 0.8 | 25.8 → 25.7 | 24.3 → **27.2** |
| load 1.0 | 25.7 → 25.8 | 24.3 → **27.3** |
| load 1.2 | 25.5 → 25.8 | 24.2 → **27.3** |

v9 one-run beats three-stage on every seed at every load ≥ 0.6 (kills 247 vs 247 at 0.8; response 961 vs 1,070 min).
The old profiling runs used libmpr-v8 and their curves missed the selftrim runs' (cc1 needed 26% headroom, atax 10%,
miniVite 11%); with v9 the profiling run's curve tracks the monitored run's (`prof_compare.csv`: only darknet and
miniVite need more than the calibrated margin), and the margin calibrated on profiling curves is smaller (q90 0.027
vs 0.045 for selftrim curves), so it packs tighter. **The paper's §3 lifecycle argument for a separate monitored run
no longer holds with v9** — decide whether to drop the stage or keep it for robustness.

### CXL ladder (cold placement, load 0.8, jobs/h)

| pool | request old → v9 | mpr | memrss-w | TARE |
|---|---|---|---|---|
| none (beta) | 21.5 → 21.5 | 25.2 → 25.0 | 22.9 → 21.8 | 25.8 → 25.7 |
| +56 ns, 64 GB/s | 26.0 → 26.1 | 30.2 → 29.8 | 27.7 → 26.0 | 30.9 → **31.1** |
| +107 ns, 64 GB/s | 25.3 → 25.3 | 29.2 → 29.0 | 27.0 → 25.3 | 30.1 → **30.3** |
| +300 ns, 64 GB/s | 22.9 → 23.1 | 26.6 → 26.3 | 24.7 → 23.1 | 27.2 → **27.5** |

## Placement

**place_libmpr (lplace, 5 reps, all exit 0)** — `tables/place_libmpr.tex`. Plan-policy times are unchanged within
±0.02; the "libmpr" column (libmpr, no plan, vs no libmpr) rises on GAP from 1.00–1.01 to **1.06–1.10**. This is the
glibc baseline, not v9: libmpr runs take the same time as before (gap-bfs 1.434 → 1.450 s), the plain runs got faster
(1.428 → 1.312 s), probably from the Nov 14 glibc update (the kernel and THP setting are unchanged since Oct 5;
plain runs keep THP, libmpr runs set MPR_NOTHP=1). CPython's pool share 0.12 → 0.26 with its new plans.

**place_combo** — `tables/place_combo.tex`. Commits and node splits unchanged; time ratios within 0.01–0.03 (llama.cpp
with reservations 0.83 → 0.81; darknet + remote 1.03 → 1.02).

**place_cxl, darknet and llama.cpp rows** — `cxl_model_v9.txt`. The pool latency measured today is lower
(+45.8 ns idle, +100.1 ns with the hog, against +56.4 / +106.8). The model takes one `lat.txt` for every program, so
in this file **only the darknet and llama.cpp rows are valid** (the other programs' runs are the old ones). darknet:
res_cold25 1.017 → 1.023 at the hog latency, +300 ns 1.041 → 1.055; llama.cpp res_cold25 1.045 → 1.014, +300 ns
1.088 → 1.065; remote 1.076 → 1.101.

## Not rerun

ml-pass / pass_preload and the stacks table (not on the A0 list). The paper itself is not in this repository.

# Follow-ups (2026-12-08, afternoon)

Scripts: `scripts/nprof_time.sh`, `scripts/v9_todo.sh` (thp, cxl, align, asim), `scripts/v9_offsets.sh`;
`resize_cluster.py` gains `RESIZE_EST_OFFSET` and `RESIZE_ALIGN_{TRUTH,GAP,EST}`; `run_cxl.sh` takes `PLACE_L`.

## Estimate pairing: report the mean over offsets

A job's truth (Table III run k) and MemRSS's estimate (monitored run k) come from independent sets of three runs, so
the pairing is arbitrary, and TARE moves by up to 1.7 jobs/h with it. `RESIZE_EST_OFFSET=o` takes the estimate from
monitored run k+o. Load 0.8, reclaim, mean of seeds; `off1/`, `off2/` hold the grids at offsets 1 and 2 (offset 0 is `../`).

| grid | policy | o0 | o1 | o2 | **mean** | kills (mean) |
|---|---|---|---|---|---|---|
| none | TARE (mpr+memrss-w) | 25.7 | 27.1 | 25.5 | **26.1** | 212 |
| native lifecycle | TARE | 25.7 | 27.2 | 25.3 | **26.1** | 206 |
| none | TARE, one profiling run | 27.2 | 26.8 | 27.2 | **27.1** | 244 |
| native | TARE, one profiling run | 27.2 | 26.5 | 27.2 | **26.9** | 242 |
| none | memrss-w | 21.8 | 24.4 | 22.3 | 22.8 | 307 |
| none | request / mpr / mpr+zacarias-past | | | | 21.5 / 25.0 / 24.2 | 0 |

On the old (Nov 19) runs Table VI's TARE row is 25.8 / 27.5 / 27.0 (mean 26.8). TARE over request: 1.21× (mean).
**One profiling run vs three stages, averaged:** 27.1 vs 26.1 jobs/h (+1.0), at more kills (244 vs 212); one run
wins at offsets 0 and 2, loses at 1 (26.8 vs 27.1, 256 vs 161 kills).

## CXL grid with one profiling run (cold placement, 64 GB/s, load 0.8, jobs/h, mean over offsets)

| pool | request | mpr | TARE three-stage | TARE one run |
|---|---|---|---|---|
| +56 ns | 26.1 | 29.8 | 31.4 (31.1 / 32.4 / 30.6) | **32.6** (32.8 / 32.2 / 32.8) |
| +107 ns | 25.3 | 29.0 | 30.6 | **31.7** |
| +300 ns | 23.1 | 26.3 | 27.7 | **28.6** |

## A1 pairing (why the align grid's wall-time TARE is 28.1 against Table VI's 25.8)

Old align runs, load 0.8, TARE jobs/h: monitored truth, own free bytes, estimate k+1 (as A1) 28.1; free bytes of
the estimate's run 27.9; estimate k 27.7, k+2 27.3; Table III truth with estimate offset 0 / 1 / 2: 26.1 / 27.6 / 27.3.
The gap is mostly the arbitrary pairing (Table VI sits at the low offset); monitored truth adds about +0.5.
The instruction-aligned estimator needs a truth run with instruction counts, so the align grid keeps the monitored
truth and averages the estimate from runs k+1 and k+2.

## A1 on v9 (align runs again with libmpr-v9 and the v9 reservations; `align/`)

| policy (load 0.8, reclaim) | old e1 | v9 e1 | v9 e2 | **v9 mean** (kills) |
|---|---|---|---|---|
| TARE, wall time (mpr+memrss-w) | 28.1 (164) | 27.8 | 28.5 | **28.2** (153) |
| TARE, instructions ±1% (mpr+memrss-i1-w) | 18.8 (436) | 18.2 | 17.1 | **17.6** (428) |
| estimator, 2 windows wall / instr | 21.4 / 17.2 | | | 21.7 / 17.6 |
| memrss-w wall / instr | 24.9 / 24.2 | | | 25.6 / 25.0 |

The conclusion holds: aligning by instructions lowers TARE's throughput by more than a third and nearly triples its kills.

## Profiling runs below 1× (nprof)

A clock mismatch: `runs/nprof` times the glibc runs as resize_eval.sh's wall clock around the Python sampler (about
+0.07 s), the profiling run as `/usr/bin/time` on the program. Timed alike (ns wall clock around the bare command, 5
interleaved pairs, `nprof_time_summary.csv`): the profiling run is **0.93–1.22× glibc (mean 1.045×, median 1.03×)**;
atax **1.19×** (0.064 → 0.076 s), NPB MG **1.08×**. Only llama.cpp stays below 1 beyond the spread (135M 0.93×,
360M 0.94×), as libmpr itself does on llama.cpp (0.88–0.92× in Table III). Highest: lulesh 1.22×, atax 1.19×, 2mm 1.11×.

## Spill costs on v9 builds for all workloads (`cxl_model_v9_all.txt`, `tables/place_cxl.tex`)

run_cxl.sh for all eight programs with libmpr-v9 and the v9 plans (680 runs, exit 0), one `lat.txt`: +54.4 ns idle,
+109.9 ns with the hog (old +56.4 / +106.8). Median |error| at the hog's latency 0.95% (old 1.51%). Cost at +300 ns,
cold plan (old → v9): darknet 0.041 → 0.034, gap-bfs 0.043 → 0.016, gap-cc 0.030 → 0.030, gap-pr 0.036 → 0.029,
gap-sssp 0.070 → 0.071, llama.cpp 0.088 → 0.065, Lua 0.259 → 0.180, CPython 0.070 → **0.132** (new plans).
This file supersedes `cxl_model_v9.txt`; §5.3's caveat can go.

## GAP's "libmpr, no plan" ratio (1.06–1.10×): THP, not libmpr (`thp_times.txt`)

| | plain glibc | libmpr, MPR_NOTHP=1 (as run_lplace.sh) | libmpr, THP left on |
|---|---|---|---|
| gap-bfs (s) | 1.322 | 1.438 | 1.316 |
| gap-pr (s) | 1.950 | 2.064 | 1.984 |

The placement runs turn THP off for libmpr (numa_maps accounting); since the glibc update plain runs gain from THP,
which they did not on Nov 8 (1.428 vs 1.434 s). Quote place_libmpr's plan columns against "libmpr, no plan", not plain.

## miniVite under-prediction baseline (27.9 vs 36.3 MB): noise

The v8 build with its linked libmpr-v8 and with libmpr-v9 preloaded, alternated, 4 runs each, glibc config: 32.6 MB
in 7 of 8 runs, one v9 run 38.6 MB. Four threads' malloc arenas make the commit jump between runs (old 25.8–32.1,
v9 34.2–40.5); a mean of three hides it. Report the median or more runs.

## Costed mode with the like-for-like profiling slowdowns (`lfl/off{0,1,2}`)

`resize_cluster.overhead_tables()` now takes the profiling run's slowdown from `runs/nprof_time_summary.csv` (same
clock) when the root has it, instead of nprof_summary's `prof_s / base_secs` (0.56–1.07 there, 0.93–1.22 here). The
libmpr runtime and monitor ratios already compare runs on one clock and are unchanged. Load 0.8, mean of offsets 0–2:

| grid | policy | jobs/h old clock → like-for-like | response (min) | kills | profiling core-h | monitored core-h |
|---|---|---|---|---|---|---|
| native (lifecycle + monitor) | TARE | 26.1 → **26.0** | 1,069 → 1,074 | 206 → 207 | 192.1 → **213.0** | 168.0 |
| native | mpr | 24.9 → 24.9 | 1,344 → 1,346 | 0 | 192.1 → 213.0 | 0 |
| native | mpr+zacarias-past | 23.4 → 23.4 | 899 → 949 | 0 | 192.1 → 213.0 | 0 |
| native_lc (libmpr ratio only) | TARE | 26.1 → 25.9 | 1,072 → 1,077 | 206 | 192.1 → 213.0 | 160.3 |
| native_nolc | TARE | 26.0 → 26.0 | 1,073 → 1,069 | 208 | 192.1 → 213.0 | 0 |
| prof_native (one profiling run) | TARE | 26.9 → **27.0** | 994 → 989 | 242 | 192.1 → 213.0 | 0 |

Profiling costs 11% more core-hours; throughput moves by at most 0.2 jobs/h. The profiling run is one job per workload.

## B. Profiler overhead below 1× (analysis of existing data)

The to-do's figures (median 0.97×, atax 0.63×, llama.cpp 0.77–0.85×) are nprof_summary's mismatched clocks (see
"Profiling runs below 1×" above). On one clock (`nprof_time_summary.csv`, 5 interleaved pairs):

- **Overall:** 0.93–1.22×, median 1.03×, mean 1.045×. "≈1×, no slowdown" is not supported; say "a median of 1.03×
  a native run, at most 1.22× (lulesh, 4.86 → 5.92 s, spread 1.21–1.24×)". Also above 1.1×: atax 1.19×, 2mm 1.11×,
  gap-sssp 1.11×, gap-cc 1.10×.
- **atax:** 1.19× (0.064 → 0.076 s; per-pair spread 1.16–1.25×), not within the spread of 1×. The 0.63× was the
  sampler's +0.07 s in the glibc time, not run-to-run spread.
- **llama.cpp:** 0.93× (135M) and 0.94× (360M), beyond the spread (0.91–0.99×, 0.92–0.96×). The cause is zero-skip.
  The profiling run's max RSS is 166 MB against glibc's 347 MB (135M) and 400 against 717 MB (360M): the KV cache's
  zeroing is skipped. libmpr's runtime with zero-skip off (`MPR_ZERO=0`, runs/ml `selfnz`) loses the speedup:
  0.827 vs 0.736 s (135M) and 2.021 vs 1.803 s (360M) with zero-skip on; glibc 0.788 and 1.996 s. llama2.c shows no
  difference (15.45 vs 15.43 s).
- **Runtime overhead (0.88–1.03× on v9):** both sides are timed on the same (sampler) clock, so the range stands.
  Below 1× only on llama.cpp (0.88–0.92×, zero-skip); without llama.cpp, 0.98–1.03× (corpus own) and 0.99–1.04×
  (held-out). "No measurable overhead" fits; explain only llama.cpp.
- **Estimator 0.99×:** not checked here (not from these runs).

# E. SIGMETRICS server runs (2026-12-08, evening)

Code: `sim.py` counts OOM kills per workload (`Sim.kills_by`); `resize_cluster.py` writes `kills_by` (JSON),
`margin_q` and `est_offset` per row and takes the margin's quantile from `RESIZE_MARGIN_Q` (default 0.9);
`tare_prof.py` follows `RESIZE_EST_OFFSET`; `compute.py` writes every run's errors to `paper_rss/data/model_runs.csv`.
All cluster runs: v9 root, reclaim truth, native costs with the like-for-like profiling slowdowns, TARE with one
profiling run (`RESIZE_PROF_RUNS`), seeds 0–2, offsets 0–2.

## Per-workload kills for TARE (`sigm/kills_by_workload.csv`, load 0.8, q = 0.9; kills per simulation)

| offset | darknet | miniVite (pass) | SQLite | atax | total |
|---|---|---|---|---|---|
| 0 | 101.7 | 101.3 | 41.3 | 0 | 244.3 |
| 1 | 101.7 | 101.3 | 18.0 | 33.3 | 254.3 |
| 2 | 101.7 | 101.3 | 23.7 | 0 | 226.7 |
| **mean** | **101.7 (42%)** | **101.3 (42%)** | **27.7 (11%)** | **11.1 (5%)** | **241.8** |

**SQLite is killed at every offset**: §5.4 (both versions) should name darknet, miniVite and SQLite, and atax at one
of three pairings. No other workload is killed at q = 0.9.

## Cluster-level margin sweep (`sigm/margin_sweep.csv`; 9 simulations per q; mean [min–max])

| q | jobs/h | response (min) | p95 (min) | kills | wasted core-h | killed workloads |
|---|---|---|---|---|---|---|
| 0.80 | 25.0 [23.8–26.0] | 1,090 | 2,280 | 418.9 [353–466] | 889 | darknet, miniVite, minife, NPB CG, SQLite, atax, gap-cc, gap-sssp |
| **0.90** | **27.0** [25.8–27.8] | **989** | 2,119 | 241.8 [202–277] | 572 | darknet, miniVite, SQLite, atax |
| 0.95 | 24.9 [24.2–25.4] | 1,217 | 2,557 | 202.3 [180–221] | 331 | darknet, miniVite |
| 1.00 | 22.5 [21.6–23.1] | 1,560 | 3,294 | 45.6 [6–89] | 139 | darknet |

Throughput peaks at q = 0.9: a lower q kills more (minife, NPB CG join), a higher one reserves more for every job.
At q = 1.0 only darknet is killed (its need, 0.15–0.17 of peak, exceeds every other workload's).
q = 0.9 reproduces `lfl/off*/grid_prof_native.csv` (27.02 jobs/h, 241.8 kills).

## Coverage at every offset (`sigm/prof_compare_o{0,1,2}.csv`, `sigm/coverage_by_offset.csv`)

`tare_prof.py` again with `RESIZE_EST_OFFSET` 0, 1, 2 (offset 0 reproduces `prof_compare.csv`). The margin the
cluster applies to the one-run policy is the leave-one-out q90 of the **profiling-curve** needs (0.021–0.030 of peak);
`prof_compare.csv`'s `covered` column compares against the selftrim needs' q90 (0.033–0.062), which is why it called
SQLite covered.

| offset | q90 need, selftrim / prof | covered (prof margin) | uncovered |
|---|---|---|---|
| 0 | 0.045 / 0.027 | 26 / 29 | darknet 0.150, miniVite 0.103, SQLite 0.043 (margin 0.021) |
| 1 | 0.044 / 0.039 | 25 / 29 | darknet 0.165, miniVite 0.108, SQLite 0.042, atax 0.039 (margin 0.025–0.026) |
| 2 | 0.059 / 0.033 | 26 / 29 | darknet 0.159, miniVite 0.123, SQLite 0.040 (margin 0.030) |

77 of 87 (88.5%). The uncovered workloads are exactly the killed ones above, offset by offset.

## Estimator error distributions (`paper_rss/data/model_runs.csv`)

One row per program, input, run and model (RSS, f̂₁ data, f̂₂ charged: 23 programs × 3 runs; MemPrint W5: one curve
per program, 22 programs), with the signed, absolute and peak errors (% of the truth's area / peak) and the group
(heavy/other). The per-program medians reproduce `data/model.csv` exactly. Absolute error, median / p90 / max:
RSS 6.5 / 21.1 / 102.4, f̂₁ 5.0 / 9.2 / 11.4, f̂₂ 7.8 / 11.9 / 53.6, MemPrint 2.2 / 12.2 / 19.0.

## Off-grid loads 0.7 and 1.4 (`lfl_offgrid/off{0,1,2}/`, same four costed grids as `lfl/`)

| policy | jobs/h 0.7 / 1.4 | response (min) 0.7 / 1.4 | kills |
|---|---|---|---|
| exact | 31.9 / 32.1 | 378 / 1,311 | 0 |
| request | 21.7 / 21.7 | 1,657 / 2,637 | 0 |
| mpr | 24.8 / 24.8 | 1,106 / 2,071 | 0 |
| mpr+zacarias-past | 23.7 / 23.3 | 569 / 1,624 | 0 |
| TARE three-stage (lifecycle + monitor) | 25.9 / 26.0 | 845 / 1,822 | 206 / 207 |
| TARE one profiling run | 26.9 / 26.8 | 752 / 1,739 | 242 / 242 |

Checked against the fluid model below (section E2).

# E2. Checks against the SIGMETRICS text (ISPASS2027 0e1f8b3, `main-sigmetrics.tex`)

Read only; nothing in `~/ISPASS2027` was changed. `analysis/journal_model.py` was run on a scratch copy of the
paper tree against this directory: every number it prints and every table and `.dat` file it writes are identical to
the committed ones, apart from the name order in one row of `journal-coverage.tex` (q = 0.9: the committed file says
"darknet, miniVite, SQLite", the script writes "SQLite, darknet, miniVite"). `paper_rss/journal_check.py` (output in
`sigm/journal_check.txt`) fits the fluid model the same way (grid loads 0.4–1.2 only) and applies it unchanged to
the off-grid loads, then checks the per-offset coverage, the margin sweep and the kills against the text.

## Fluid model at loads 0.7 and 1.4 (λ = 61.1 jobs/h per unit load and k = 1,103, both from the grid)

| policy | wait 0.7 (h): sim / fluid | wait 1.4 (h): sim / fluid |
|---|---|---|
| exact peak allocation | 26.7 / 25.1 (−6%) | 43.1 / 38.0 (−12%) |
| Estimator curve only | 21.7 / 23.3 (+7%) | 38.2 / 36.1 (−5%) |
| Site Runtime only | 17.6 / 18.7 (+7%) | 33.7 / 31.5 (−6%) |
| **TARE** | 11.7 / 15.2 (**+30%**) | 28.1 / 28.2 (0%) |
| exact curve, unshrunk | 5.4 / 8.8 (+61%) | 21.0 / 21.5 (+2%) |
| exact curve, shrunk | 2.7 / 6.2 (+133%) | 16.9 / 18.8 (+11%) |
| dyn. oracle | 9.5 / 21.6 | 26.3 / 34.6 |
| dyn. look-back | 8.6 / 20.7 | 26.2 / 34.5 |

* The 12 off-grid fixed-reservation points: R² = 0.952 with the grid's k; refitting k on all 42 points gives 1,112
  and R² = 0.965 (paper: 0.967 over 30). The model holds out of sample.
* The deployable policies' error at 1.4 is at most 5.1 h (12%, exact peak allocation). At 0.7 TARE's wait is 3.5 h
  (30%) below the prediction, outside the paper's "within 4.5 hours (17%)" for loads ≥ 0.8. It is the same sign as
  the paper's backfilling explanation (2.6 h too high at 0.8), and it grows as the load falls.
* The bounds are over-predicted by 3.3–3.6 h at 0.7, as at the grid loads.
* Dynamic provisioning waits 12.1 h less than predicted at 0.7 and 8.3–8.4 h less at 1.4. The paper's "9 to 12 hours
  less ... at loads 0.6 to 1.0" holds at 0.7. At 1.4 the gap shrinks, as at 1.2 (9.0–9.3 h).
* Amplification (Eq. amp), TARE against exact peak allocation: predicted / simulated wait ratio 1.65 / 2.29 at 0.7 and
  1.35 / 1.53 at 1.4 (paper at 0.8: 1.58 / 1.96). The model under-predicts the gain at every load from 0.6 to 1.4.

## Load-sweep claims extended to 0.7 and 1.4

All of these hold at both off-grid loads:

* Throughput is flat from 0.6 up for every policy (saturation): request 21.5–21.8, TARE 26.7–27.0, shrunk 33.3–34.9.
* The order of the four rows (peak < estimator < Site Runtime < TARE) holds in throughput and response time.
* TARE completes more jobs per hour than look-back (26.9 vs 23.7 at 0.7; 26.8 vs 23.3 at 1.4).
* Look-back responds sooner (569 vs 752 min at 0.7; 1,624 vs 1,739 at 1.4). TARE responds sooner only at 0.4.
* Paired TARE/peak gain: 1.20–1.28 at 0.7 and 1.20–1.27 at 1.4. Response speedup: 1.87–2.76 at 0.7 and 1.41–1.69 at 1.4.

Decomposition (Little's law): TARE's factors at 0.7 match 0.8 within 0.02: u ×1.10, η ×1.13, 1/D̄ ×0.99 and X ×1.24.
At 1.4, TARE's u rises to ×1.19 but 1/D̄ falls to ×0.94, so X is ×1.24. The paper's "neither component changes D̄" is
then off by 6%. Look-back's D̄ penalty grows from 1/D̄ ×0.71 to ×0.64.

## Margin coverage at every estimate offset (paper Table "coverage", offset 0 only)

| q | guarantee | observed, offset 0 / 1 / 2 | mean margin (% of peak), 0 / 1 / 2 |
|---|---|---|---|
| 0.70 | 65.5% | 69.0 / 69.0 / 69.0% | 0.63 / 1.08 / 0.53 |
| 0.80 | 75.9% | 79.3 / 79.3 / **75.9**% | 1.65 / 1.80 / 1.90 |
| 0.90 | 86.2% | 89.7 / **86.2** / 89.7% | 2.85 / 3.77 / 3.38 |
| 0.95 | 89.7% | 93.1 / 93.1 / 93.1% | 7.91 / 8.19 / 8.99 |
| 1.00 | 96.6% | 96.6 / 96.6 / 96.6% | 14.86 / 16.29 / 15.73 |

"At every quantile, the observed coverage meets the guarantee" holds at all three offsets, with equality at two
cells (bold). At q = 0.9, offset 1 leaves atax uncovered as well (need 3.9% against a margin of 2.5–2.6%). SQLite's
need is 4.2% at offset 1 and 4.0% at offset 2, against 4.3% at offset 0. Needs above 2.5% of peak:

* offset 0: darknet 15.0, miniVite 10.3, SQLite 4.3
* offset 1: darknet 16.5, miniVite 10.8, SQLite 4.2, atax 3.9
* offset 2: darknet 15.9, miniVite 12.3, SQLite 4.0, GAP sssp 3.2, atax 2.9

The text says "two need 10% or more", which holds at every offset.

## Text that the new runs contradict or can support

1. **§5 "Response-time gap to oracle bounds"** says darknet and miniVite are killed and rerun 242 times per stream.
   Per workload, the 241.8 kills are darknet 101.7 and miniVite 101.3 (42% each), SQLite 27.7 (11%; at every
   offset: 41.3, 18.0, 23.7) and atax 11.1 (5%; offset 1 only). SQLite should be named. The §5.8 coverage paragraph
   already lists SQLite as uncovered, so the two paragraphs disagree.
2. **§5.8 "Tail cost of full coverage"** argues from the margin alone; the cluster sweep supports it directly. At
   q = 1.0, TARE completes 22.5 jobs/h (−17%), responds in 1,560 min against 989, and still kills darknet 46 times. At
   q = 0.95: 24.9 jobs/h, 202 kills. At q = 0.8: 25.0 jobs/h, 419 kills (minife, NPB CG, GAP cc/sssp join). q = 0.9 is the
   throughput optimum of the four; the wasted core-hours fall monotonically, 889 → 572 → 330 → 139.
3. **Fluid-model accuracy** ("within 4.5 hours (17%)" at loads ≥ 0.8): at 1.4 it is 5.1 h (12%), and at 0.7 TARE is
   off by 30%. The R² claim holds out of sample (0.952 on the 12 new points).
4. **Table nprof (`tables/nprof.tex`)** still has the old-clock libmpr column (atax 0.63×, llama.cpp 0.77×/0.85×,
   NPB MG 0.88×, median 0.97×). The text two paragraphs earlier now quotes the like-for-like numbers (median 1.03×,
   LULESH 1.22×, llama.cpp 0.93×) from `nprof_time_summary.csv`, so the table and the text disagree.
5. Everything else that the journal-only text quotes was reproduced exactly from this directory. That covers λ = 61.1,
   k = 1,103, R² = 0.967, the 1.58/1.96 amplification, the decomposition percentages, the paired ranges (1.21–1.31,
   1.67–2.31; against look-back 1.10–1.25 and 0.74–1.27, 3 of 9), and coverage 86.2%/89.7% with margins 2.8% and 14.9%.

# F. Sensitivity of the cluster gain and the ladder on Lisa (2026-12-08, night)

Data: `$V/tare/sens/`, `$V/tare/sens_own/`, `$V/tare/lisa/` (V = `~/memprint-data/2026-12-08-v9`). Runner:
`scripts/sens_lisa.sh {sens,own,lisa,lisa9}`; tables: `paper_rss/sens_lisa_tables.py` →
`sens/{sensitivity,sensitivity_own,lisa_s3,lisa_s9}.{csv,tex}` (bordered, paired ranges as in Table VI).
Setup is the costed `lfl` setup at load 0.8 (`--overheads native`, `RESIZE_LIFECYCLE=monitor`). TARE runs are
3 seeds × 3 estimate offsets. Peak, Site Runtime and look-back rows are 3 seeds, because the offset does not
change them. The old `tab:rss-sens` was not reused.

Code added to `resize_cluster.py` (the defaults reproduce `lfl` off0 seed 0 bit for bit):
- `RESIZE_WINDOWS` sets the curve windows (default 20).
- `--beta` and `--pool` set the remote slowdown and the pool size; `--local` already existed.
- `RESIZE_RECLAIM_DELAY` (s): the simulator had no reclaim cost. Now freed bytes count as reclaimable only after the
  gap has stayed open for the full delay (a sliding minimum of the gap over the delay). This makes it a cost in
  memory held, not in time. The margin is not recalibrated for it.
- `RESIZE_LOAD_REF=own` scales the stream to the cluster under test, not to the default one.
- `RESIZE_TRACE=lisa` (see the Lisa section below).

## Sensitivity (one knob at a time; `sens/sensitivity.tex`)

| Setting | TARE gain | range | resp. speedup | range | SRT | look-back | note |
|---|---|---|---|---|---|---|---|
| **Default** (32×128 GB, 1 TB pool, β 0.5, 20 windows) | **1.26×** | 1.21–1.31 | **1.93×** | 1.67–2.31 | 1.16× | 1.09× | = Table VI |
| β 0.25 | 1.25× | 1.18–1.28 | 2.12× | 1.71–2.68 | 1.14× | 1.06× | |
| β 1.0 | 1.25× | 1.17–1.31 | 1.76× | 1.54–2.02 | 1.16× | 1.10× | |
| Windows 10 | 1.16× | 1.10–1.20 | 1.66× | 1.37–1.94 | 1.16× | 1.09× | kills 270 (NPB CG, perl, GAP join) |
| **Windows 40** | **0.90×** | 0.80–0.98 | 0.91× | 0.72–1.10 | 1.16× | 1.09× | kills 398, atax 193 of them |
| Reclaim delay 1 s | 1.22× | 1.18–1.28 | 1.86× | 1.59–2.22 | 1.15× | 1.07× | kills 267 |
| Reclaim delay 10 s | 1.22× | 1.16–1.28 | 1.86× | 1.55–2.26 | 1.15× | 1.10× | kills 267 |
| Reclaim delay 60 s | 1.21× | 1.17–1.26 | 1.85× | 1.59–2.21 | 1.14× | 1.10× | kills 299 (python, GAP, lua) |
| *Capacity, load 0.8 against each cluster's own memory (`sens_own`):* | | | | | | | |
| No pool | 1.10× | 1.07–1.12 | 2.34× | 2.00–2.66 | 1.08× | 0.92× | 1,112 jobs > 128 GB left out |
| Pool 0.5 TB | 1.20× | 1.15–1.24 | 1.50× | 1.36–1.63 | 1.12× | 1.00× | |
| Pool 2 TB | 1.15× | 1.10–1.18 | 2.13× | 1.87–2.27 | 1.07× | 1.11× | |
| Local 64 GB | 1.19× | 1.17–1.21 | 1.46× | 1.40–1.55 | 1.11× | 1.10× | |
| Local 256 GB | 1.12× | 1.08–1.16 | 2.15× | 1.81–2.85 | 1.07× | 0.87× | |

The capacity knobs were also run on the default stream (`sensitivity.tex`). There, no pool (0.97×) and 256 GB local
(1.01×) leave the cluster nearly idle (responses of 49–55 min), so those rows measure an unloaded cluster, not the
policy. Use the own-load rows in the paper.

**Claims.**
- **The gain holds** under every remote slowdown β (1.25×), every reclaim delay up to 60 s (1.21–1.22×, kills
  242 → 299), and every pool and local-memory size once the load is kept at 0.8. TARE beats exact peak
  allocation in every one of these settings: the worst paired run is 1.07×.
- **It shrinks** as memory gets plentiful: 1.10× with no pool, 1.12× at 256 GB, 1.15× at a 2 TB pool. The response
  speedup does not shrink with it (2.1–2.3×).
- **The curve window count is the sensitive knob.** At 10 windows the gain is 1.16×. At 40 windows TARE *loses* to
  peak allocation (0.90×, 0.80–0.98): finer windows let atax's estimate undercut its short spikes, and atax is
  killed 193 times (2,086 wasted core-h). The default of 20 is near the optimum, not a safe middle value. A
  Limitations sentence should say that the window count was tuned. Site Runtime and look-back do not use the
  curve, so their rows do not change with it.
- TARE against look-back stays at or above 1.00× in all settings except windows 40 (0.71–0.91). In the own-load
  2 TB-pool row it is 0.98–1.11.

## The ladder on the Lisa trace (`sens/lisa_s9.tex`; `lisa_s3.tex` = seeds 0–2 only)

Driver: the limit study's `lisa_run.py` uses `run.Setup` and has no `mpr*` policies. I therefore added
`RESIZE_TRACE=lisa` to `resize_cluster.py`. It replays `lisa_stream.trace` arrivals, runtimes and node counts on a
Lisa-shaped cluster: 32 nodes × 16 cores, pool = 32 × local / 4, load 0.8 against its own memory. Each job takes a
workload's v9 curve. The scale maps the glibc peak RSS of that curve to the job's measured Lisa peak, and the seed
picks both the trace window and the mapping, as in the limit study. Costs and overheads are those of `lfl`.
9 seeds (0–8); MemRSS rows × 3 offsets = 27 runs.

| Policy | 32 GB: jobs/h | gain | resp. speedup | 16 GB: jobs/h | gain | resp. speedup |
|---|---|---|---|---|---|---|
| Exact peak allocation | 4.40 | 1.00× | 1.00× | 1.62 | 1.00× | 1.00× |
| Estimator curve only | 4.87 | 1.09× | 1.31× | 1.88 | 1.30× | 1.60× |
| Site Runtime only | 5.19 | 1.16× | 1.21× | 1.93 | 1.17× | 1.23× |
| **TARE** | 5.14 | **1.19×** | **1.46×** | 2.22 | **1.37×** | **1.79×** |
| Site Runtime + look-back | 5.48 | 1.25× | 1.59× | 1.79 | 1.05× | 1.40× |
| Exact curve, unshrunk (bound) | 5.84 | 1.37× | 1.75× | 2.11 | 1.39× | 1.84× |
| Exact curve, shrunk (bound) | 5.97 | 1.40× | 1.93× | 2.56 | 1.53× | 2.30× |

Gains and speedups are mean paired ratios to exact peak allocation for the same seed. The jobs/h column is the
plain mean over seeds; the paired gain is the per-seed ratio, averaged. The two can rank rows differently.

- **TARE is the top of the four-row ladder in both sizes on paired gain and on response.** Against Site Runtime only,
  TARE is higher in 23/27 runs at 32 GB (1.03×) and 21/27 at 16 GB (1.17×). It responds sooner in 20/27 and 23/27.
- **The strict four-row order does not hold.** At 16 GB the estimator-only row (1.30×, range 0.92–2.01) is above
  Site Runtime only (1.17×). At 32 GB the plain jobs/h means put Site Runtime only (5.19) above TARE (5.14), and
  the 3-seed run (`lisa_s3`) had TARE below Site Runtime on both measures.
- **Look-back beats TARE at 32 GB:** 1.25× against 1.19×, and TARE is higher in only 6/27 runs. At 16 GB TARE wins in
  27/27 runs (1.32×), because look-back restarts 669 jobs and wastes 45,735 core-h.
- Kills are expensive on Lisa. Lisa jobs are long (median 13 min, mean 235 min), so the ~229 TARE kills (the same
  four workloads as in Table VI) waste about 5,900 core-h, against 572 on the synthetic stream.
- Bounds: exact unshrunk over exact peak gives 1.37× at 32 GB, against 1.29× in the limit study
  (`2026-10-23-lisa`, uncosted `run.Setup`). That is the same direction and a similar size.

**Suggested intro sentence (not applied; the paper was not edited).** The request was to add the sentence only if
the four-row order holds. Strictly, it does not, so I recommend leaving the bullet as it is. If you want a wins-only
sentence, the defensible one is:
"On the Lisa trace, TARE raises throughput by 1.19× and 1.37× over exact peak allocation, at 32 and 16 GB per node,
more than either of its components alone." It would need a caveat if look-back appears nearby: look-back is ahead at
32 GB.

# G. Sampling interval vs curve error (2026-12-09; Limitations "Fixed sampling interval")

Scripts: `paper_rss/sampling_error.py` (offline, no program runs), `scripts/sampling_grid.sh` +
`paper_rss/sampling_cluster.py` (cluster ladder). Output: `sampling/` (`sampling_error.txt`, `sampling_summary.csv`,
`sampling_by_spw.csv`, `sampling_by_workload.csv`, `sampling_points.csv`, `sampling_run_to_run.csv`,
`sampling_cluster.{csv,tex}`); runs in `$V/tare/sampling/<interval>/`.

**Method.** The estimator's trace is TARE's 5 ms profiling monitor (`$V/tare/prof/<w>/prof-{1,2,3}.monitor.csv`, the
curve `mpr+memrss-w` uses), for 29 workloads with 3 runs each. Each trace is downsampled to 10, 50 and 500 ms and
5 s by keeping every k-th sample, at up to 20 phases. MemRSS's curve (data + file bytes less the glibc base) is
rebuilt as in `resize_cluster.py`: K = 200 slots, then 20 windows widened by one (`oracles.curve(..., windows=20,
widen=1)`). The coarse curves are binned by time (each slot holds the largest sample in it, and an empty slot holds
the previous sample), so a sparse trace keeps its clock; the 5 ms reference is binned the same way.
Errors are shares of the 5 ms curve's peak, the unit of TARE's margin. TARE's margin is a headroom of margin × the
estimate's peak, with a recalibrated mean of 3.3% over workloads at 5 ms. *Under* is the largest shortfall below the
5 ms curve in any window, which is what the margin must absorb. *Peak* is the error of the curve's maximum.

Caveat on the reference: at 5 ms several short runs already have few samples per window: atax 0.8 (14 samples in
0.07 s), NPB MG 3.0, llama.cpp-n32 6.2, SQLite 10.6. For these, the 5 ms curve is itself coarse. The two
5 ms binnings (by sample index, as the simulator does, and by time) already differ by up to 0.60 of peak, at one
step of llama.cpp-n32 that lands on a window boundary.

## Error per interval (median over runs × phases per workload, then median / max over the 29 workloads)

| Interval | samples/window, median (min) | under, median | under, max | peak error, median | peak error, worst workload | workloads over the 3.3% margin |
|---|---|---|---|---|---|---|
| 10 ms | 9.9 (0.35) | 0.4% | 17.3% | 0.0% | −2.5% | 8 (llama.cpp-n32, atax, GAP bfs/cc/pr/sssp, SQLite, NPB MG) |
| 50 ms | 2.0 (0.05) | 3.0% | 72.6% | 0.0% | −19.6% | 14 |
| 500 ms | 0.20 (0.05) | 34.7% | 92.7% | −0.3% | −34.7% | 20 |
| 5 s | 0.05 | 23.2% | 95.0% | −23.2% | −95.0% | 16 |
| *run-to-run at 5 ms* | — | 0.2% | 9.1% | 0.0% | 0.0% | 4 |

At 500 ms and 5 s a run keeps one or two samples, held flat over the run. The curve then overestimates as often as
it misses, which is why some "under" values at 5 s are lower than at 500 ms. Most of the 10 ms misses are short
spikes of one or two samples: GAP's spike just before exit, and llama.cpp-n32's weight load.

## Error against samples per window (all workloads × runs × intervals × phases)

| samples per window ≥ | points | workloads | under, p90 | under, max | share over 3.3% | over the margin |
|---|---|---|---|---|---|---|
| 5 | 366 | 26 | 1.6% | 19.9% | 6.8% | GAP ×4, lua, LULESH, miniVite, SQLite |
| 10 | 144 | 14 | 0.7% | 10.4% | 2.8% | gap-pr, lua |
| **15** | 96 | 11 | 0.6% | **2.6%** | 0 | — |
| 20 | 42 | 7 | 0.0% | 0.7% | 0 | — |

**N = 15 samples per window (300 per run): the curve stays within 2.6% of its peak, inside the 3.3% margin, for every
workload, run and phase.** Caveat: only the 11 workloads with ≥ 30 samples per window at 5 ms (runs ≥ about 3 s)
reach that density after downsampling, so the rule is tested on longer runs only.

## Cluster ladder with the resampled curves (`sampling_cluster.tex`)

TARE on the default costed cluster (load 0.8, 3 seeds × 3 offsets), its curve from the resampled profiling trace,
with the margin **recalibrated** on the resampled curves, as a deployment at that interval would be. Paired with the
exact peak allocation of `sens/base_0`.

| Profiling interval | gain | range | response speedup | range | kills | margin | uncovered |
|---|---|---|---|---|---|---|---|
| 5 ms, as recorded (= Table VI) | 1.26× | 1.21–1.31 | 1.93× | 1.67–2.31 | 242 | 3.3% | atax, darknet, miniVite, SQLite |
| 5 ms, binned by time (control) | 1.25× | 1.19–1.31 | 1.91× | 1.65–2.20 | 201 | 3.3% | same |
| 10 ms | 1.18× | 1.12–1.22 | 1.65× | 1.41–1.96 | 182 | 6.7% | atax, darknet, gap-bfs, miniVite |
| 50 ms | **0.74×** | 0.71–0.81 | 0.64× | 0.58–0.70 | 478 | 33.2% | atax, gap-bfs, gap-cc, NPB MG |
| 500 ms | 0.47× | 0.45–0.48 | 0.31× | 0.30–0.33 | 1,554 | 100.6% | atax, NPB MG, perl |
| **15 samples per window** | **1.26×** | 1.21–1.31 | 1.92× | 1.67–2.22 | 200 | 3.3% | same as 5 ms |

- **A fixed coarse interval costs more than the curve error alone suggests.** The margin is the leave-one-out q90 of
  all workloads' needs, so the short runs' misses raise every workload's headroom. It doubles at 10 ms
  (6.7%, gain 1.26× → 1.18×), and at 50 ms it reaches 33% and TARE loses to peak allocation (0.74×; atax and NPB MG
  are killed 282 and 158 times).
- **The run-scaled interval costs nothing:** 1.26× [1.21–1.31], the same as the 5 ms control, with the same margin and
  the same uncovered workloads. It coarsens 11 of the 29 workloads: quicksilver, python, darknet and kripke to
  10 ms, gemm to 15 ms, llama2c-42M, minife and LULESH to 20 ms, 2mm to 25 ms, jacobi-2d to 40 ms and
  llama2c-110M to 50 ms. The other 18 run for under 3 s and stay at 5 ms (they would need a finer interval than
  5 ms to reach 15 samples per window).
- The binning control (index vs time) moves kills 242 → 201 (darknet 102 → 60) but not the gain (1.26 vs 1.25).

**Suggested Limitations sentence (not applied).** "The interval can scale with the run length: 15 samples per window
(300 per run) keep the curve within 2.6% of its peak, inside the 3.3% margin, and leave the cluster gain unchanged
(1.26×); a fixed 10 ms interval already doubles the margin and lowers the gain to 1.18×." Precise version for the
caveat: the 15-sample rule was tested on the 11 workloads that run for ≥ 3 s; runs shorter than 1.5 s have fewer
than 15 samples per window even at 5 ms.

# H. Window count calibrated like the margin (2026-12-09; Limitations "Tuned window count")

Scripts: `scripts/windows_grid.sh`, `paper_rss/windows_calib.py`. Output: `windows/` (`windows_calib.txt`,
`windows_by_count.csv`, `windows_calib.csv`, `windows_runs.csv`, `windows.tex`, `windows_per_workload.{txt,csv}`).
Runs: `$V/tare/windows/`.

**Setup.** TARE (`mpr+memrss-w`, one profiling run) on the default costed cluster: reclaim truth, native costs, the
margin recalibrated at every count. Loads 0.4–1.4, seeds 0–5, estimate offsets 0–2: 108 runs per count. Peak
allocation is run once (the count does not touch it), and every ratio is paired by seed and load. The 20-window rows
at load 0.8, seeds 0–2 reproduce `lfl` exactly (27.022 jobs/h, 1.26× [1.21–1.31]).
New option: `RESIZE_WINDOWS=sec<τ>` gives each workload one window per τ seconds of its profiling run (median of its
3 monitored runs), clipped to 5–40.

## Gain by window count (mean over seeds × offsets; `windows.tex`)

| Windows | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.4 | all loads | range | resp. speedup | kills | wasted core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 1.11 | 1.16 | 1.17 | 1.16 | 1.17 | 1.16 | 1.15× | 1.03–1.28 | 1.91× | 263 | 421 |
| 15 | 1.13 | 1.22 | 1.22 | 1.22 | 1.22 | 1.22 | 1.20× | 1.04–1.30 | 2.08× | 226 | 467 |
| **20** | **1.14** | **1.25** | **1.25** | **1.25** | **1.25** | **1.25** | **1.23×** | 1.04–1.34 | 2.31× | 238 | 560 |
| 25 | 1.13 | 1.22 | 1.22 | 1.21 | 1.21 | 1.21 | 1.20× | 1.05–1.32 | 2.11× | 279 | 607 |
| 30 | 1.06 | 1.08 | 1.09 | 1.07 | 1.08 | 1.08 | 1.08× | 0.96–1.23 | 1.50× | 322 | 1,125 |
| 40 | 0.88 | 0.89 | 0.88 | 0.88 | 0.88 | 0.88 | 0.88× | 0.73–1.05 | 0.89× | 405 | 2,468 |
| 1 per 0.05 s (5–40) | 1.14 | 1.27 | 1.27 | 1.27 | 1.27 | 1.26 | **1.25×** | 1.03–1.37 | **2.44×** | 261 | 583 |
| 1 per 0.1 s | 1.12 | 1.20 | 1.21 | 1.20 | 1.20 | 1.21 | 1.19× | 1.02–1.37 | 2.14× | 309 | 477 |
| 1 per 0.2 s | 1.10 | 1.15 | 1.15 | 1.14 | 1.15 | 1.15 | 1.14× | 1.01–1.34 | 1.77× | 315 | 561 |

## Held-out choice (largest mean gain on the calibration split, tested on the rest; `windows_calib.csv`)

| Split | chosen | best on test | loss |
|---|---|---|---|
| seeds 0–2 → 3–5 | 20 | 20 | 0% |
| loads 0.4/0.8/1.2 → 0.6/1.0/1.4 | 20 | 20 | 0% |
| leave one seed out (6 folds) and one load out (6 folds) | 20 in 12/12 | 20 in 12/12 | 0% |
| same with the per-workload rules as candidates | 1 per 0.05 s in all | 1 per 0.05 s in all | 0% |

The response speedup as the objective gives the same choices. 20 is the best fixed count at every load and for
every seed, so the held-out choice cannot miss.

**Why: a property of the programs, not of the stream.** Changing the seed or the load does not change what sets the
best count, so these splits test stability, not transfer to new programs. The offline check per workload
(`windows_per_workload.txt`) measures the reserved memory-time needed to cover every run with the workload's own
headroom. By that measure, more windows are better for 24 of 29 workloads, and 40 is best for most of them. The
exception that sets the cluster optimum is atax: 14 samples in 0.07 s. At 40 windows its curve has windows with no
sample, its need jumps to 0.947 of peak (0.03 at 20), and the leave-one-out margin rises from 2.8% to 6.1% for
everyone (offset 0). The fixed count is therefore capped by the shortest run's samples per window, the same limit
section G found for the interval. The per-job rule removes the cap: atax 5, NPB MG 6, llama.cpp-n32 13, SQLite 22,
and 40 for the 15 runs ≥ 2 s. It beats 20 by 1.2% in gain (higher in 80/108 paired runs, 0.96–1.05) and by 5% in
response (sooner in 92/108).

**Suggested Limitations paragraph (not applied; the paper at 0e1f8b3 has no "Tuned window count" paragraph and no
§5 "Curve windows" paragraph, so these are new text).**
"\textbf{Window count.} A cluster chooses the window count on held-out runs, as it chooses the margin. On our stream,
the held-out choice is 20 windows on every split of seeds and loads, and it matches the best count on the held-out
runs. More windows fail once the shortest runs hold fewer samples than windows: at 40, atax's 14 samples leave windows
empty and TARE falls below peak allocation (0.88×). One window per 50\,ms of run, clipped to 5–40, removes this limit
and gains slightly more (1.25× against 1.23×). The splits vary the stream, not the programs, so a new program with
very short runs may need its own count."

**Suggested §5 sentence ("Curve windows").** "The window count is calibrated, not tuned by hand: chosen on held-out
seeds or loads it is 20 in every split, within 0\% of the best on the rest (1.23× over loads 0.4–1.4), while 10 and
40 windows give 1.15× and 0.88×."

**Paper text the runs contradict.** `sections/3-design.tex` says that "at 5 ms, every one of the 20 windows holds at
least one sample even on our shortest runs (0.1 s)". atax runs for 0.07 s and has 14 samples, so 6 of its 20 windows
hold none.

# I. Cost of the allocation-size limits (2026-12-09; Limitations "Allocation-size coverage")

Script: `paper_rss/size_coverage.py` (offline, no program runs; the profiles are local on iforgot). Output:
`sizes/size_coverage.{csv,txt}`.

**Where the data comes from.** Neither profiler times blocks below 64 KB: the Pin tool's blocks file and libmpr's
`MPR_PROFILE` both keep only blocks ≥ 64 KB (`-sites_block_min` / `MPR_MIN` = 65536). Pin's `_sites.csv` has
per-site totals for every block, but no timeline. So there are two measures:

- **A. Resident data over time (all 29 workloads).** TARE's profiling run (`tare/prof/<w>/prof-k`) has the native
  blocks file (birth and death in µs since start-up; resident bytes at death, from `mincore`) and the 5 ms monitor of
  the same run. At each sample I take the live blocks by band (≥ 256 KiB: the placement plan; 64 KB – 256 KiB: served
  by the Site Runtime but outside the plan) against `data_bytes` (anonymous RSS less the allocator's free bytes).
  **The rest is blocks below 64 KB plus anonymous memory outside malloc** (stacks, .bss, the program's own mmaps,
  e.g. pymalloc's arenas), so it is an upper bound on the small-block share. I report the share at the data peak
  (the first sample within 0.1% of the maximum, the exit sample excluded) and of memory-time. Each value is the
  median of 3 runs. The LLM runs go through a wrapper, so I take the program's blocks file, not the one written for
  bash or dirname.
- **B. Heap memory-time by block size (the 23 non-LLM workloads; Pin `-sites` v3 at the cluster's input).** Blocks
  ≥ 64 KB: touched bytes × lifetime. Blocks < 64 KB: each site's totals less its large blocks, using mean touched
  bytes per block × summed lifetime. Lifetimes are in Pin's clock (memory references). This measure counts heap
  blocks only, and it says how much of A's rest is small heap blocks.

| | A: below 64 KB + non-malloc, share of peak | A: share of memory-time | A: 64 KB – 256 KiB, peak | A: below 256 KiB (outside the plan), peak | B: heap memory-time in blocks < 64 KB | B: heap memory-time in 64–256 KiB |
|---|---|---|---|---|---|---|
| **Median** (29 / 23 workloads) | **1.6%** | 2.0% | 0.1% | 3.2% | 0.2% | 0.0% |
| Max | 99.6% (SQLite) | 90.9% (Python) | 13.6% (llama2c-15M) | 100% (SQLite) | 57.5% (Perl) | 27.6% (cc1) |
| **SQLite** | **99.6%** | 89.3% | 0.4% | 100% | 47.9% | 1.7% |
| **Perl** | **77.9%** | 76.4% | 0.0% | 77.9% | 57.5% | 0.1% |
| **Lua** | **61.1%** | 56.1% | 0.0% | 61.1% | 44.1% | 0.0% |
| Python | 89.4% | 90.9% | 0.1% | 89.5% | 27.9% | 4.3% |
| cc1 | 91.4% | 90.1% | 4.6% | 96.0% | 40.1% | 27.6% |
| llama.cpp (3 configurations) | 41–45% | 38–45% | 3.4–3.8% | 45–48% | — | — |

Every other workload has less than 16% of its peak outside blocks ≥ 64 KB: miniVite 15.4%, llama2c-110M 9.9%,
quicksilver 7.3%, darknet 4.3%, and the rest below 2%. That is 19 of 29 workloads with less than 2% of the peak
outside large blocks. The 64 KB – 256 KiB band (in the runtime, outside the plan) is small everywhere: median 0.1%;
llama2c-15M 13.6%, llama2c-42M 8.1%, quicksilver 4.9%, cc1 4.6%.

**The two measures disagree in two places.**
- **Python** (A 89% vs B 28%): most of A's rest is pymalloc's own mmapped arenas, which are not malloc blocks at all.
- **SQLite** (A 89% vs B 48% of memory-time): SQLite's page cache grows by doubling blocks up to 32 MB. These
  live long in Pin's clock (memory references) but briefly in wall time.

So the Limitations paragraph's list (SQLite, most of Perl, half of Lua) is right, and the right unit is "outside the
runtime's blocks". The paper should not claim that this is all glibc small blocks, and Python and cc1 belong on the
list.

**Suggested Limitations sentence (not applied).** "Memory outside blocks of at least 64 KB, small blocks and the
mappings a program makes itself, is 1.6% of the peak footprint on the median workload, but 99.6% on SQLite, 78% on
Perl, 61% on Lua and around 90% on Python and cc1; blocks of 64–256 KiB, served but not placed, hold a median of
0.1% (at most 14%)."
