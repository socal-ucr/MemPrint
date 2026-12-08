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
