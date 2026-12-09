"""Sampling interval vs curve error (Limitations "Fixed sampling interval"). No program runs: the 5 ms monitor traces
of TARE's profiling runs (v9 root, tare/prof/<w>/prof-{1,2,3}.monitor.csv) are downsampled to 10, 50, 500 ms and
5 s (every k-th sample, at every phase up to MAX_PHASES), and MemRSS's curve (data + file bytes less the glibc
base, as resize_cluster.workloads) is rebuilt at the cluster study's resolution (K slots, 20 windows widened by one,
resize_cluster._widened) and compared with the 5 ms curve.

Errors are shares of the 5 ms curve's peak, the unit of TARE's margin (headroom = margin x the estimate's peak):
  under    largest shortfall of the downsampled curve below the 5 ms curve in any window (what the margin must absorb)
  absmax   largest |difference| in any window
  peak     (downsampled peak - 5 ms peak) / 5 ms peak (negative: missed)
For scale, the same errors between two 5 ms runs of the same workload (run-to-run). Slots are filled by time (each
slot the largest sample inside it, an empty slot holding the previous sample), so a coarse trace keeps its clock.

  python sampling_error.py [V]   -> $OUT/sampling_{points,summary,by_spw}.csv and printout
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/MemPrint/analysis"))
from memprint.sched.model import K, at_slots   # noqa: E402
from memprint.sched import oracles             # noqa: E402

V = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/memprint-data/2026-12-08-v9")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/tare/v9/sampling")
WINDOWS = 20
DT = 0.005
INTERVALS = (0.010, 0.050, 0.500, 5.0)
MAX_PHASES = 20
MARGIN = 0.033   # TARE's margin on profiling curves: mean over workloads of the leave-one-out q90 need (sampling_cluster.py)


def widened(c):
    return oracles.curve(c, 0.0, windows=WINDOWS, widen=1)


def base_of(w):
    """The glibc base run's smallest RSS, as resize_cluster.workloads (first base run of RESIZE_ROOT/runs)."""
    if w == "minivite":
        fs = sorted(glob.glob(f"{V}/runs/minivite-v4/none-[0-9].csv"))
    else:
        fs = sorted(glob.glob(f"{V}/runs/ml/{w}/base-[0-9].csv")) or sorted(glob.glob(f"{V}/runs/corpus/{w}/base-[0-9].csv"))
    fs = [f for f in fs if os.path.getsize(f)]
    return pd.read_csv(fs[0]).rss_bytes.min()


def binned(s, v, T):
    """K slots of [0, T] by time: each slot the largest sample in it; an empty slot holds the previous sample
    (before the first sample: the first)."""
    slot = np.minimum((np.asarray(s) / T * K).astype(int), K - 1)
    out = np.full(K, np.nan)
    for i, x in zip(slot, v):
        out[i] = x if np.isnan(out[i]) else max(out[i], x)
    first = out[~np.isnan(out)][0]
    last = first
    for i in range(K):
        if np.isnan(out[i]):
            out[i] = last
        last = out[i]
    return out


def errors(c, ref):
    p = ref.max()
    d = (c - ref) / p
    return dict(under=max(0.0, -d.min()), absmax=np.abs(d).max(), peak=(c.max() - p) / p)


def main():
    rows, r2r, sanity = [], [], []
    for d in sorted(glob.glob(f"{V}/tare/prof/*/")):
        w = d.rstrip("/").split("/")[-1]
        fs = sorted(glob.glob(f"{d}/prof-[0-9].monitor.csv"))
        if not fs:
            continue
        b = base_of(w)
        refs = []
        for f in fs:
            t = pd.read_csv(f).dropna()
            s = t.seconds.to_numpy(float)
            v = np.maximum(t.data_bytes + t.file_bytes - b, 0).to_numpy(float)
            T = s[-1] + DT
            ref = widened(binned(s, v, T))
            refs.append(ref)
            official = widened(at_slots(v, K))
            sanity.append(np.abs(official - ref).max() / ref.max())
            for iv in INTERVALS:
                k = int(round(iv / DT))
                for ph in np.unique(np.linspace(0, k - 1, min(k, MAX_PHASES)).astype(int)):
                    idx = np.arange(ph, len(s), k)
                    if not len(idx):
                        continue
                    c = widened(binned(s[idx], v[idx], T))
                    rows.append(dict(workload=w, run=os.path.basename(f).split(".")[0], seconds=T, n5ms=len(s),
                                     interval_ms=iv * 1000, phase=ph, samples=len(idx), spw=len(idx) / WINDOWS,
                                     **errors(c, ref)))
        for i in range(len(refs)):
            for j in range(len(refs)):
                if i != j:
                    r2r.append(dict(workload=w, **errors(refs[j], refs[i])))
    os.makedirs(OUT, exist_ok=True)
    P = pd.DataFrame(rows)
    P.to_csv(f"{OUT}/sampling_points.csv", index=False)
    R = pd.DataFrame(r2r)
    R.to_csv(f"{OUT}/sampling_run_to_run.csv", index=False)
    print(f"{P.workload.nunique()} workloads; time-binned 5 ms curve vs resize_cluster's at_slots curve: "
          f"max diff {max(sanity):.4f} of peak")

    # per workload and interval: typical (median over runs x phases) and worst (max)
    g = P.groupby(["interval_ms", "workload"])
    W = pd.DataFrame(dict(spw=g.spw.median(), under=g.under.median(), under_worst=g.under.max(),
                          absmax=g.absmax.median(), absmax_worst=g.absmax.max(),
                          peak=g.peak.median(), peak_worst=g.peak.min())).reset_index()
    W.to_csv(f"{OUT}/sampling_by_workload.csv", index=False)
    rw = R.groupby("workload").agg(under=("under", "median"), absmax=("absmax", "median"), peak=("peak", "median"))
    S = []
    for iv, x in W.groupby("interval_ms"):
        S.append(dict(interval_ms=iv, spw_median=x.spw.median(), spw_min=x.spw.min(),
                      under_median=x.under.median(), under_max=x.under.max(), under_worst=x.under_worst.max(),
                      absmax_median=x.absmax.median(), absmax_max=x.absmax.max(),
                      peak_median=x.peak.median(), peak_min=x.peak.min(), peak_worst=x.peak_worst.min(),
                      over_margin=int((x.under > MARGIN).sum()), over_margin_worst=int((x.under_worst > MARGIN).sum()),
                      who=", ".join(f"{a} {u:.3f}" for a, u in x.sort_values("under", ascending=False)
                                    .query("under > @MARGIN")[["workload", "under"]].itertuples(index=False))))
    S.append(dict(interval_ms=-1, under_median=rw.under.median(), under_max=rw.under.max(),
                  absmax_median=rw.absmax.median(), absmax_max=rw.absmax.max(),
                  peak_median=rw.peak.median(), peak_min=rw.peak.min(),
                  over_margin=int((rw.under > MARGIN).sum())))
    S = pd.DataFrame(S)
    S.to_csv(f"{OUT}/sampling_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nper interval: median and max over workloads (each workload: median over its 3 runs x phases; "
          "worst: max over them); -1 = run-to-run at 5 ms")
    print(S.round(4).to_string(index=False))

    bins = [0, 0.5, 1, 2, 3, 5, 10, 20, 50, 1e9]
    labels = ["<0.5", "0.5-1", "1-2", "2-3", "3-5", "5-10", "10-20", "20-50", ">=50"]
    P["spw_bin"] = pd.cut(P.spw, bins, right=False, labels=labels)
    B = P.groupby("spw_bin", observed=True).agg(
        points=("under", "size"), workloads=("workload", "nunique"),
        under_median=("under", "median"), under_p90=("under", lambda u: u.quantile(0.9)), under_max=("under", "max"),
        absmax_median=("absmax", "median"), absmax_p90=("absmax", lambda u: u.quantile(0.9)),
        peak_p10=("peak", lambda u: u.quantile(0.1)), peak_min=("peak", "min"),
        share_over_margin=("under", lambda u: (u > MARGIN).mean())).reset_index()
    B.to_csv(f"{OUT}/sampling_by_spw.csv", index=False)
    print("\nby samples per window (all workloads x runs x intervals x phases)")
    print(B.round(4).to_string(index=False))
    print("\nper workload at 5 ms: samples per window")
    print(P.groupby("workload").n5ms.median().div(WINDOWS).sort_values().round(1).to_string())
    print("\nper workload typical under-error by interval")
    print(W.pivot(index="workload", columns="interval_ms", values="under").round(3).to_string())


if __name__ == "__main__":
    main()
