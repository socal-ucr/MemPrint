"""The -w curve's window count, calibrated like the margin (scripts/windows_grid.sh). Per run (count, offset, seed,
load): TARE's throughput gain and response speedup over exact peak allocation at the same seed and load. A count is
chosen on a calibration split (largest mean gain) and tested on the rest: does it match the test split's best count,
and how much gain is lost if not?

Splits: seeds 0-2 / 3-5 (all loads); loads 0.4, 0.8, 1.2 / 0.6, 1.0, 1.4 (all seeds); leave one seed out (6 folds);
leave one load out (6 folds). Candidates: the fixed counts, and with them the per-workload counts (sec<tau>).

  python windows_calib.py   -> data/tare/v9/windows/{windows_runs,windows_by_count,windows_calib}.csv, .tex, .txt
"""
import glob
import os

import numpy as np
import pandas as pd

V = os.path.expanduser("~/memprint-data/2026-12-08-v9/tare/windows")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/tare/v9/windows")
FIXED = ["10", "15", "20", "25", "30", "40"]
LOADS = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4]
SEEDS = list(range(6))


def runs():
    req = pd.read_csv(f"{V}/native.csv")
    req = req[req.policy == "request"].set_index(["seed", "load"])
    rows = []
    for d in sorted(glob.glob(f"{V}/*/")):
        c = d.rstrip("/").split("/")[-1]
        for f in sorted(glob.glob(f"{d}/prof_o[0-9].csv")):
            x = pd.read_csv(f)
            x = x[x.policy == "mpr+memrss-w"]
            b = req.loc[list(zip(x.seed, x.load))]
            rows.append(pd.DataFrame(dict(count=c, offset=x.est_offset.to_numpy(), seed=x.seed.to_numpy(),
                                          load=x.load.to_numpy(), throughput=x.throughput.to_numpy(),
                                          gain=x.throughput.to_numpy() / b.throughput.to_numpy(),
                                          speedup=b.steady_response.to_numpy() / x.steady_response.to_numpy(),
                                          kills=x.kills.to_numpy(), wasted_core_h=x.wasted_core_h.to_numpy())))
    return pd.concat(rows, ignore_index=True)


def choose(R, cands, metric="gain"):
    m = R[R["count"].isin(cands)].groupby("count")[metric].mean()
    return m.idxmax(), m


def split(R, cands, calib, test, metric="gain"):
    c, _ = choose(calib, cands, metric)
    best, mt = choose(test, cands, metric)
    return dict(chosen=c, best_on_test=best, match=c == best, chosen_test=mt[c], best_test=mt[best],
                lost_pct=100 * (mt[best] - mt[c]) / mt[best], default20_test=mt.get("20", np.nan))


def main():
    R = runs()
    os.makedirs(OUT, exist_ok=True)
    R.to_csv(f"{OUT}/windows_runs.csv", index=False)
    out = []
    pd.set_option("display.width", 250)

    # every count: mean gain over all runs and per load
    by = R.groupby("count").agg(runs=("gain", "size"), gain=("gain", "mean"), gain_min=("gain", "min"),
                                gain_max=("gain", "max"), speedup=("speedup", "mean"), kills=("kills", "mean"),
                                wasted_core_h=("wasted_core_h", "mean"))
    per_load = R.pivot_table(index="count", columns="load", values="gain", aggfunc="mean")
    by = by.join(per_load.add_prefix("gain_l"))
    order = FIXED + sorted(c for c in by.index if c not in FIXED)
    by = by.loc[[c for c in order if c in by.index]]
    by.to_csv(f"{OUT}/windows_by_count.csv")
    out.append("per count, all seeds 0-5 x loads 0.4-1.4 x offsets 0-2 (gain: TARE / exact peak, same seed and load)")
    out.append(by.round(3).to_string())
    out.append("\nbest count per load (fixed): " + ", ".join(
        f"{l}: {per_load.loc[FIXED, l].idxmax()} ({per_load.loc[FIXED, l].max():.3f}; 20: {per_load.loc['20', l]:.3f})"
        for l in per_load.columns))
    out.append("best count per seed (fixed, mean over loads): " + ", ".join(
        f"{s}: {g.idxmax()}" for s, g in [(s, R[(R.seed == s) & R["count"].isin(FIXED)].groupby("count").gain.mean())
                                         for s in SEEDS]))

    rows = []
    for cname, cands in (("fixed", FIXED), ("fixed + per-workload", list(by.index))):
        for metric in ("gain", "speedup"):
            sp = [("seeds 0-2 -> 3-5", R[R.seed.isin([0, 1, 2])], R[R.seed.isin([3, 4, 5])]),
                  ("loads 0.4/0.8/1.2 -> 0.6/1.0/1.4", R[R.load.isin([0.4, 0.8, 1.2])], R[R.load.isin([0.6, 1.0, 1.4])])]
            sp += [(f"leave seed {s} out", R[R.seed != s], R[R.seed == s]) for s in SEEDS]
            sp += [(f"leave load {l} out", R[R.load != l], R[R.load == l]) for l in LOADS]
            for name, a, b in sp:
                rows.append(dict(candidates=cname, metric=metric, split=name, **split(R, cands, a, b, metric)))
    C = pd.DataFrame(rows)
    C.to_csv(f"{OUT}/windows_calib.csv", index=False)
    out.append("\nheld-out choice (largest mean on the calibration split) against the test split's best")
    out.append(C.round(4).to_string(index=False))
    for (cn, m), g in C.groupby(["candidates", "metric"]):
        lo = g[g.split.str.startswith("leave")]
        out.append(f"{cn:22} {m:8}: leave-one-out folds matching {lo.match.sum()}/{len(lo)}, mean loss "
                   f"{lo.lost_pct.mean():.2f}%, max {lo.lost_pct.max():.2f}%")
    txt = "\n".join(out)
    open(f"{OUT}/windows_calib.txt", "w").write(txt + "\n")
    print(txt)

    tex = ["% Generated by MemPrint paper_rss/windows_calib.py (scripts/windows_grid.sh): TARE's throughput gain over exact",
           "% peak allocation on the default costed cluster, by window count (margin recalibrated at each); mean over seeds",
           "% 0-5 x offsets 0-2 per load; sec<tau>: one window per tau seconds of the workload's run, clipped to 5-40.",
           r"\begin{tabular}{|l|" + "r|" * (len(LOADS) + 2) + "}", r"\hline",
           "Windows & " + " & ".join(f"{l:g}" for l in LOADS) + r" & All & Kills \\", r"\hline"]
    for c, r in by.iterrows():
        lab = f"1 per {float(c[3:]):g}\\,s" if c.startswith("sec") else c
        tex.append(f"{lab} & " + " & ".join(f"{r[f'gain_l{l}']:.2f}" for l in LOADS) +
                   f" & {r.gain:.2f}$\\times$ & {r.kills:.0f} \\\\")
    tex += [r"\hline", r"\end{tabular}"]
    open(f"{OUT}/windows.tex", "w").write("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
