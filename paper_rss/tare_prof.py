#!/usr/bin/env python3
"""One profiling run instead of two? MemRSS's curve (anon - allocator free + file RSS, less the runtime's base) from
libmpr's monitored profiling run (tare_runs.sh prof) against the curve from the shrunk build's monitored run (selftrim,
memrss_cluster.sh), per workload on the progress axis (K samples), and the headroom each needs to cover the shrunk
build's reclaim truth (resize_cluster.Setup.need: the largest (truth - estimate) / estimate peak over its runs, widened
as mpr+memrss-w). The profiling-run curve can replace the shrunk run's if every workload needs no more headroom with it
than the calibrated margin (the q90 of the other workloads' needs with the selftrim curve, leave one out).

    RESIZE_EST_RUNS=<memrss-cluster runs> PYTHONPATH=analysis python paper_rss/tare_prof.py <prof runs dir> [out.csv]
"""
import sys

import numpy as np
import pandas as pd

from memprint.sched import resize_cluster as rc

prof_dir = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None
st = rc.Setup(3000)
need_self = {w: st.need("reclaim", "mpr", "w")[w] for w in st.names}
rc.PROF_RUNS = prof_dir
wl_prof = rc.workloads()
rows = []
for w in st.names:
    s_runs = st.wl[w]["mpr_memrss"]
    p_runs = wl_prof.get(w, {}).get("mpr_memrss") or []
    if not p_runs:
        rows.append(dict(workload=w, prof_runs=0))
        continue
    sp = np.median([x.max() for x in s_runs])
    pp = np.median([x.max() for x in p_runs])
    # pointwise: each profiling curve against each selftrim curve, the largest gap either way, as a share of the
    # selftrim peak (what a margin is measured in)
    over = max(float(np.max(p - s)) for p in p_runs for s in s_runs) / max(sp, 1e-12)
    under = max(float(np.max(s - p)) for p in p_runs for s in s_runs) / max(sp, 1e-12)
    # the headroom the profiling curve needs over the shrunk build's reclaim truth (as Setup.need, -w shape)
    m = 0.0
    for k, (rss, com) in enumerate(st.wl[w]["mpr_reclaim"]):
        e = rc._shape(p_runs[(k + rc.EST_OFFSET) % len(p_runs)], "w")   # (RESIZE_EST_OFFSET, as Setup.need)
        m = max(m, float(np.max((rss - e) / max(e.max(), 1e-12))))
    rows.append(dict(workload=w, prof_runs=len(p_runs), self_peak_mb=sp / 1e6, prof_peak_mb=pp / 1e6,
                     peak_ratio=pp / max(sp, 1e-12), prof_above=over, prof_below=under,
                     need_self=need_self[w], need_prof=m,
                     margin=float(np.quantile([v for x, v in need_self.items() if x != w], 0.9))))
d = pd.DataFrame(rows)
d["covered"] = d.need_prof <= d.margin
pd.set_option("display.width", 200)
print(d.round(3).to_string(index=False))
print("workloads whose profiling curve needs more than the calibrated margin:", int((~d.covered).sum()),
      "(with the selftrim curve:", int((d.need_self > d.margin).sum()), ")")
print("q90 need: selftrim", round(float(np.quantile(d.need_self, 0.9)), 3), "prof", round(float(np.quantile(d.need_prof.dropna(), 0.9)), 3))
if out:
    d.to_csv(out, index=False)
