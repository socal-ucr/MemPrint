#!/usr/bin/env python3
"""Summaries of the libmpr-v9 rerun root (scripts/v9_rerun.sh): the resize study's own summarizers (in the old root,
which name it in one string) run against the new root, and the native profiling run's spread.

    ~/environments/memfp/bin/python paper_rss/v9_summary.py <v9 root>
writes <root>/runs/corpus/summary.csv, runs/inputs/summary.csv, runs/inputs-v2/summary.csv, runs/nprof_summary.csv
(profile time: the first profiling run, as before) and runs/nprof_spread.csv (every profiling run against the mean
glibc run: prof_x per run, min, max)."""
import glob
import os
import sys

import pandas as pd

OLD = "~/memprint-data/2026-10-12-resize"
V = os.path.abspath(sys.argv[1])
R = os.path.expanduser(OLD)


def run(script, argv=()):
    src = open(os.path.join(R, script)).read()
    assert OLD in src, script
    src = src.replace(OLD, V)
    old_argv, sys.argv = sys.argv, [script, *argv]
    try:
        exec(compile(src, script, "exec"), {"__name__": "__main__"})
    finally:
        sys.argv = old_argv


run("summarize_corpus.py")
run("ml/inputs_summary.py")
run("ml/inputs_v2_summary.py")
run("resize_summary.py", ["nprof"])

rows = []
for d in sorted(glob.glob(f"{V}/runs/nprof/*/")):
    s = pd.read_csv(f"{d}/summary.txt", sep=r"\s+", header=None, names=["label", "rss", "commit", "secs", "hash", "status"])
    base = s[s.label.str.startswith("base-")].secs
    prof = [float(open(f).read().split()[0]) for f in sorted(glob.glob(f"{d}/profile-[0-9].time"))]
    rows.append(dict(name=d.rstrip("/").split("/")[-1], base_mean_s=base.mean(), base_min_s=base.min(),
                     base_max_s=base.max(), **{f"prof{k + 1}_s": p for k, p in enumerate(prof)},
                     prof_x_mean=sum(prof) / len(prof) / base.mean(), prof_x_min=min(prof) / base.mean(),
                     prof_x_max=max(prof) / base.mean()))
t = pd.DataFrame(rows).set_index("name")
t.to_csv(f"{V}/runs/nprof_spread.csv")
print(t.round(3).to_string())
