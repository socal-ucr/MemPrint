#!/usr/bin/env python3
"""The TARE experiments' detailed results (paper_rss/data/tare/*.csv) as markdown tables -> paper_rss/data/tare/RESULTS.md.

    ~/environments/memfp/bin/python paper_rss/tare_results.py
"""
import os

import pandas as pd

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/tare")
r = lambda f: pd.read_csv(f"{D}/{f}")
M = ["throughput", "steady_response", "kills", "restarts", "fallbacks"]
NAMES = {"throughput": "jobs/h", "steady_response": "response (min)", "kills": "kills", "restarts": "restarts",
         "fallbacks": "fallbacks", "profiling_core_h": "profiling (core-h)", "monitored_core_h": "monitored (core-h)"}


def md(df, digits=1):
    df = df.round(digits).rename(columns=NAMES)
    idx = list(df.index.names) if any(df.index.names) else [""]
    head = [" / ".join(map(str, i)) if isinstance(i, tuple) else str(i or "") for i in idx] + [str(c) for c in df.columns]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for k, v in df.iterrows():
        k = k if isinstance(k, tuple) else (k,)
        rows.append("| " + " | ".join([str(x) for x in k] + [f"{x:,.{digits}f}" if isinstance(x, float) else str(x)
                                                             for x in v]) + " |")
    return "\n".join(rows)


def section_lifecycle(out):
    rows = []
    for f, tag in [("grid_none.csv", "no costs"), ("grid_native_nolc.csv", "native costs, 1 profiling run"),
                   ("grid_native_lc.csv", "lifecycle (monitored run at libmpr's ratio)"),
                   ("grid_native.csv", "lifecycle + monitor thread's slowdown")]:
        d = r(f)
        d["variant"] = tag
        rows.append(d)
    d = pd.concat(rows)
    d = d[d.policy.str.contains("memrss")]
    for load in sorted(d.load.unique()):
        x = d[d.load == load].groupby(["policy", "variant"], sort=False)[
            ["throughput", "steady_response", "kills", "profiling_core_h", "monitored_core_h"]].mean()
        x = x.sort_index(level=0, sort_remaining=False)
        out.append(f"\n**Load {load}**\n\n" + md(x) + "\n")


def section_dynamic(out):
    for f, tag in [("grid_none.csv", "no costs"), ("grid_native.csv", "native costs (MemRSS rows with the lifecycle "
                                                                     "and the monitor's slowdown)")]:
        d = r(f)
        out.append(f"\n### {tag}\n")
        for load in sorted(d.load.unique()):
            x = d[d.load == load].groupby("policy")[M].mean().sort_values("throughput", ascending=False)
            out.append(f"\n**Load {load}**\n\n" + md(x) + "\n")
    d = r("grid_none.csv")
    p = d.pivot_table(index=["load", "seed"], columns="policy", values=["throughput", "steady_response"])
    t, s = p["throughput"], p["steady_response"]
    x = pd.DataFrame({"TARE - look-back dyn. (jobs/h)": t["mpr+memrss-w"] - t["mpr+zacarias-past"],
                      "TARE - oracle dyn. (jobs/h)": t["mpr+memrss-w"] - t["mpr+zacarias"],
                      "TARE - look-back dyn. (response, min)": s["mpr+memrss-w"] - s["mpr+zacarias-past"]})
    out.append("\n### Per seed, no costs (TARE = mpr+memrss-w)\n\n" + md(x, 2) + "\n")


def section_cxl(out):
    d = r("grid_cxl.csv")
    d["col"] = [("beta 0.5" if p == "beta" else f"{p} +{int(di)} ns, " + ("unbounded" if b == 0 else f"{int(b)} GB/s"))
                for p, di, b in zip(d.placement, d.d_idle, d.bw_gbs)]
    order = ["request", "memrss-w", "mpr", "mpr+memrss-w"]
    for load in sorted(d.load.unique()):
        x = d[d.load == load]
        for v, title in [("throughput", "jobs/h"), ("steady_response", "response (min)"), ("kills", "kills")]:
            y = x.pivot_table(index="policy", columns="col", values=v).reindex(order)
            cols = ["beta 0.5"] + sorted(c for c in y.columns if c != "beta 0.5")
            out.append(f"\n**Load {load}, {title}**\n\n" + md(y[cols].T) + "\n")


def section_prof(out):
    d = r("prof_compare.csv").set_index("workload")
    out.append("\n" + md(d, 3) + "\n")
    rows = []
    for f, tag in [("grid_none.csv", "selftrim curve, no costs"), ("grid_prof_none.csv", "profiling-run curve, no costs"),
                   ("grid_native_nolc.csv", "selftrim curve, native costs"),
                   ("grid_prof_native.csv", "profiling-run curve, native costs (1 profiling run)"),
                   ("grid_native.csv", "selftrim curve, lifecycle + monitor")]:
        x = r(f)
        x["variant"] = tag
        rows.append(x)
    x = pd.concat(rows)
    x = x[x.policy.isin(["mpr+memrss-w", "mpr+memrss-peak", "mpr+memrss"])]
    for load in sorted(x.load.unique()):
        y = x[x.load == load].groupby(["policy", "variant"], sort=False)[["throughput", "steady_response", "kills"]].mean()
        y = y.sort_index(level=0, sort_remaining=False)
        out.append(f"\n**Load {load}**\n\n" + md(y) + "\n")


def section_scale(out):
    d = r("scale_summary.csv").set_index(["workload", "config"])
    out.append("\n" + md(d, 3) + "\n")


out = ["# TARE experiments: detailed results\n",
       "Generated by `paper_rss/tare_results.py` from the CSVs in this directory (see README.md for how each was made).",
       "Means over seeds 0-2 (cluster) or 3 runs (programs). Truth: reclaim (RSS less the allocator's free bytes).",
       "TARE = `mpr+memrss-w` (libmpr build, MemRSS's widened curve). Response = steady-window response time.\n",
       "## 1. Costed lifecycle row\n", "MemRSS policies only, by cost variant."]
section_lifecycle(out)
out.append("\n## 2. TARE vs libmpr + dynamic provisioning (same truth)\n")
section_dynamic(out)
out.append("\n## 3. Full TARE: shrink + curve + cold placement (per-workload pool cost, cxl_sim.py tare)\n")
out.append("Unbounded = no bandwidth limit (idle latency); 64 GB/s = iterate-until-settles loaded latency.")
section_cxl(out)
out.append("\n## 4. One profiling run instead of two\n")
out.append("Per workload: MemRSS peak from the selftrim runs and the profiling runs (MB), the largest pointwise gap "
           "either way (share of the selftrim peak), and the headroom each curve needs to cover the libmpr build's "
           "reclaim truth (-w shape) against the calibrated margin (q90 of the other workloads' selftrim needs).")
section_prof(out)
out.append("\n## 5. Cost of under-prediction (MPR_SCALE)\n")
out.append("darknet's reservations are all `dead` (0 bytes predicted), so scaling does not change them. beyond_mb: "
           "libmpr's report, per site max(resident at free - predicted, 0), summed. Faults from /usr/bin/time.")
section_scale(out)
open(os.path.join(D, "RESULTS.md"), "w").write("\n".join(out) + "\n")
print("wrote", os.path.join(D, "RESULTS.md"))
