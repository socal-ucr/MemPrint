# TARE experiments (MemRSS + libmpr), 2026-12-07

Detailed tables: [RESULTS.md](RESULTS.md) (`paper_rss/tare_results.py` regenerates it from the CSVs here).
Raw program runs and simulator logs: `~/memprint-data/2026-12-07-tare/` (`prof/`, `scale/`, `*.jsonl`, `*.log`).
Every cluster run uses the reclaim truth (RSS less the allocator's free bytes) and the MemRSS cluster runs of
`~/memprint-data/2026-11-19-memrss-cluster/runs` (`RESIZE_EST_RUNS`), loads 0.4 to 1.2, seeds 0-2, 128 GB local.
TARE = `mpr+memrss-w`. Response = steady-window response time (min).

## Files

| file | made by | what |
|---|---|---|
| grid_none.csv | `scripts/tare_cluster.sh grid` | cost-free: the ladder (request, mpr, memrss[-w/-peak], mpr+memrss[-w/-peak], exact curves) and dynamic provisioning (zacarias, zacarias-past, on both builds). Every row shared with `../memrss_cluster/grid_reclaim.csv` is identical |
| grid_native.csv | same, `RESIZE_LIFECYCLE=monitor --overheads native` | all of the above with native costs; MemRSS rows with the lifecycle, the monitored run charged the monitor thread's slowdown |
| grid_native_lc.csv | same, `RESIZE_LIFECYCLE=1` | MemRSS rows, lifecycle with the monitored run at libmpr's runtime ratio only |
| grid_native_nolc.csv | same, `--overheads native` | MemRSS rows, native costs without the lifecycle (one profiling run, as before) |
| grid_cxl.csv | `scripts/tare_cluster.sh cxl` (`paper_rss/cxl_sim.py tare`) | request, memrss-w, mpr, mpr+memrss-w with each workload's measured pool cost (cold and random plans, +56/+107/+300 ns, unbounded and 64 GB/s) and the flat beta = 0.5; loads 0.8 and 1.2 |
| prof_compare.csv | `scripts/tare_runs.sh prof`, `paper_rss/tare_prof.py` | MemRSS's curve from the monitored profiling run against the selftrim run's, per workload |
| grid_prof_none.csv, grid_prof_native.csv | `resize_cluster` with `RESIZE_PROF_RUNS` | the mpr+memrss rows with libmpr's curve from the profiling run (no costs; native, one profiling run) |
| scale_summary.csv | `scripts/tare_runs.sh scale`, `paper_rss/tare_scale.py` | darknet, miniVite (pass build), 6 LLM configurations at MPR_SCALE 0.1, 0.25, 0.5, 1 and glibc, 3 runs each (libmpr-v9; miniVite's linked v8) |

## The lifecycle (code: `analysis/memprint/sched/resize_cluster.py`, `RESIZE_LIFECYCLE`)

With costs, a MemRSS policy has no curve before a workload's monitored run. On the libmpr build the workload's
1st job is the profiling run (glibc build under the native profiler, holding the request, as before) and its 2nd
the monitored shrunk run, holding `mpr_request` (the runtime's peak). On the glibc build the 1st job is the
monitored run, holding the request. `monitor` charges the monitored run the monitor thread's slowdown, from
`~/memprint-data/2026-10-27-rsstrim/runs_thread` (selftrim / base and trim / base of the same session; up to 1.24x
on darknet), instead of libmpr's runtime ratio alone.

## Findings (load 0.8)

1. **Costed lifecycle.** TARE 25.8 jobs/h, 1,120 min, 199 kills with the lifecycle and the monitor's cost (cost-free:
   25.8, 1,088, 204). 197 core-h profiling + 168 core-h monitored runs; only 29 of 3,000 jobs pay them.
2. **Against libmpr + dynamic provisioning.** Look-back (mpr+zacarias-past) 24.8 jobs/h, 677 min, 957 restarts and
   81 fallbacks; oracle (mpr+zacarias) 23.9, 844, 739 restarts. With costs: TARE 25.8 / 1,120 vs look-back 24.6 / 785.
   TARE wins throughput on all 3 seeds at 0.8 (+0.2 to +1.6 jobs/h), but not on every seed at 0.4 and 1.2;
   dynamic provisioning wins response time at every load and seed.
3. **Full TARE (cold placement).** Jobs/h with a 64 GB/s pool, cold plan: +56 ns 30.9 (libmpr 30.2, MemRSS 27.7,
   request 26.0); +300 ns 27.2 (26.6, 24.7, 22.9); random at +300 ns 26.4. Flat beta: 25.8. Kills unchanged.
   The cold-plan costs were measured on the glibc build's placement runs and are applied to every build.
4. **One profiling run.** Peaks match within 1.5% (miniVite -10%), but the timing differs: the q90 needed
   headroom rises 0.068 -> 0.101, and the cluster drops to 24.3 jobs/h, 1,269 min. Keep the three-stage lifecycle.
5. **Under-prediction.** darknet's reservations are all `dead` (0 bytes predicted), so MPR_SCALE is a no-op there.
   miniVite: commit 18.2 -> 13.1 MB at 0.1x, 13.0 MB touched beyond it; llama.cpp 360M: 25.4 -> 24.2 MB, 9.6 MB
   beyond (1.4 MB beyond even at 1x); llama2.c: no change. Output, peak RSS and time unchanged; no extra major faults.
