#!/usr/bin/env python3
"""The cost of under-prediction (tare_runs.sh scale): per workload and MPR_SCALE, mean over the runs of the run time
(/usr/bin/time, and against glibc), peak RSS and peak commit (the sampler, MB), the bytes resident beyond the
commitment at free (libmpr's report: per site, resident - predicted where positive, MB), major and minor page faults,
and whether every run's output hash equals glibc's.

    python paper_rss/tare_scale.py <scale dir> [out.csv]
"""
import glob
import os
import sys

import pandas as pd

d = sys.argv[1]
rows = []
for w in sorted(os.listdir(d)):
    s = pd.read_csv(f"{d}/{w}/summary.txt", sep=r"\s+", header=None,
                    names=["label", "rss", "commit", "secs", "hash", "status"])
    s["cfg"] = s.label.str.replace(r"-\d+$", "", regex=True)
    base_hash = set(s[s.cfg == "base"].hash)
    base_t = None
    for cfg, g in s.groupby("cfg", sort=False):
        t = [open(f"{d}/{w}/{l}.time").read().split() for l in g.label]
        t = [x[-4:] for x in t if len(x) >= 4]
        beyond = []
        for l in g.label:
            f = f"{d}/{w}/{l}.report"
            if os.path.exists(f) and os.path.getsize(f):
                r = pd.read_csv(f)
                beyond.append(float((r.resident - r.predicted).clip(lower=0).sum()))
        secs = sum(float(x[0]) for x in t) / len(t)
        if cfg == "base":
            base_t = secs
        rows.append(dict(workload=w, config=cfg, runs=len(g), secs=secs, time_x=secs / base_t if base_t else None,
                         peak_rss_mb=g.rss.mean() / 1e6, peak_commit_mb=g.commit.mean() / 1e6,
                         beyond_mb=sum(beyond) / len(beyond) / 1e6 if beyond else 0.0,
                         major_faults=sum(int(x[2]) for x in t) / len(t), minor_faults=sum(int(x[3]) for x in t) / len(t),
                         status_ok=bool((g.status == 0).all()), output_same=set(g.hash) <= base_hash))
x = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(x.round(3).to_string(index=False))
if len(sys.argv) > 2:
    x.to_csv(sys.argv[2], index=False)
