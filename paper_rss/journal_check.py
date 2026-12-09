#!/usr/bin/env python3
"""Check the SIGMETRICS journal-only claims (ISPASS2027/analysis/journal_model.py, sections 5-evaluation and
3-design) against the runs the paper does not use: loads 0.7 and 1.4 (v9/lfl_offgrid), estimate offsets 1 and 2 for
the margin coverage (v9/sigm/coverage_by_offset.csv), the margin quantile sweep (v9/sigm/margin_sweep.csv) and the
per-workload kills (v9/sigm/kills_by_workload.csv). Reads only; writes nothing in the paper's tree.

    ~/environments/memfp/bin/python paper_rss/journal_check.py [v9 dir] > v9/sigm/journal_check.txt

The fluid model's lambda and k are fitted exactly as journal_model.py fits them (grid loads 0.4-1.2, policies that
hold a fixed reservation) and are then applied unchanged to the off-grid loads.
"""
import collections
import csv
import math
import os
import sys

import numpy as np

V9 = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tare", "v9")
GRID = [0.4, 0.6, 0.8, 1.0, 1.2]
OFF = [0.7, 1.4]
ROWS = [("native", "request"), ("native", "memrss-w"), ("native", "mpr"), ("prof", "mpr+memrss-w"),
        ("native", "mpr+zacarias"), ("native", "mpr+zacarias-past"), ("native", "exact"), ("native", "mpr-exact")]
DEPLOY = ("request", "memrss-w", "mpr", "mpr+memrss-w")


def load(sub):
    g = collections.defaultdict(dict)
    for off in "012":
        for fn, kind in (("grid_native.csv", "native"), ("grid_prof_native.csv", "prof")):
            for r in csv.DictReader(open(os.path.join(V9, sub, f"off{off}", fn))):
                g[(kind, r["policy"], float(r["load"]))][(r["seed"], off)] = r
    return g


G = load("lfl")
G.update(load("lfl_offgrid"))


def runs(kind, pol, L, col):
    return {k: float(r[col]) for k, r in G[(kind, pol, L)].items()}


def mean(kind, pol, L, col):
    v = list(runs(kind, pol, L, col).values())
    assert len(v) == 9, (kind, pol, L, len(v))
    return float(np.mean(v))


# ---- fluid model, fitted on the grid only (same code as journal_model.py)
c = mean("native", "mpr-exact", 0.4, "throughput") / 0.4
held = [(k, p) for k, p in ROWS if "zacarias" not in p]
pts = [(k, p, L, mean(k, p, L, "throughput"), mean(k, p, L, "steady_wait") / 60) for k, p in held for L in GRID]
f = np.array([max(0.0, 1 / X - 1 / (c * L)) for _, _, L, X, _ in pts])
W = np.array([w for *_, w in pts])
k = float(f @ W / (f @ f))
r2 = 1 - float(((W - k * f) ** 2).sum() / ((W - W.mean()) ** 2).sum())
print(f"fluid model fitted on the grid: lambda = {c:.1f} jobs/h per unit load, k = {k:.0f} jobs, R^2 = {r2:.3f} "
      f"over {len(pts)} points")


def fluid(X, L):
    return k * max(0.0, 1 / X - 1 / (c * L))


print("\noff-grid loads, model applied unchanged (wait in hours, mean of 9 runs):")
print(f"  {'policy':18s} {'load':>4s} {'jobs/h':>7s} {'wait':>6s} {'fluid':>6s} {'err':>6s} {'rel':>5s}")
off_pts = []
for kind, p in ROWS:
    for L in OFF:
        X, w = mean(kind, p, L, "throughput"), mean(kind, p, L, "steady_wait") / 60
        q = fluid(X, L)
        print(f"  {p:18s} {L:4.1f} {X:7.1f} {w:6.1f} {q:6.1f} {q - w:+6.1f} {100 * (q - w) / w:+4.0f}%")
        if "zacarias" not in p:
            off_pts.append((p, L, w, q))
Wo = np.array([w for *_, w, _ in off_pts])
Po = np.array([q for *_, q in off_pts])
print(f"  fixed-reservation policies, {len(off_pts)} off-grid points: R^2 = "
      f"{1 - ((Wo - Po) ** 2).sum() / ((Wo - Wo.mean()) ** 2).sum():.3f}, max |err| {np.abs(Po - Wo).max():.1f} h")
dep = [(p, L, w, q) for p, L, w, q in off_pts if p in DEPLOY]
print(f"  deployable policies: max |err| {max(abs(q - w) for *_, w, q in dep):.1f} h, max rel "
      f"{100 * max(abs(q - w) / w for *_, w, q in dep):.0f}%  (paper, grid loads >= 0.8: 4.5 h, 17%)")
# all 40 fixed-reservation points together, k refitted
allp = pts + [(kk, p, L, mean(kk, p, L, "throughput"), mean(kk, p, L, "steady_wait") / 60) for kk, p in held for L in OFF]
fa = np.array([max(0.0, 1 / X - 1 / (c * L)) for _, _, L, X, _ in allp])
Wa = np.array([w for *_, w in allp])
ka = float(fa @ Wa / (fa @ fa))
print(f"  k refitted on all {len(allp)} points: {ka:.0f} jobs, R^2 = "
      f"{1 - ((Wa - ka * fa) ** 2).sum() / ((Wa - Wa.mean()) ** 2).sum():.3f}")

print("\nwait amplification (Eq. amp), TARE vs exact peak allocation:")
for L in [0.6, 0.7, 0.8, 1.0, 1.2, 1.4]:
    lam = c * L
    Xb, Xt = mean("native", "request", L, "throughput"), mean("prof", "mpr+memrss-w", L, "throughput")
    Wb, Wt = mean("native", "request", L, "steady_wait"), mean("prof", "mpr+memrss-w", L, "steady_wait")
    amp = (Xt * (lam - Xb)) / (Xb * (lam - Xt)) if Xt < lam else float("nan")
    tag = " (off-grid)" if L in OFF else ""
    print(f"  load {L}: lambda {lam:.1f}, X {Xb:.1f} -> {Xt:.1f} ({Xt / Xb:.3f}x), predicted wait ratio {amp:.2f}, "
          f"simulated {Wb / Wt:.2f}{tag}")

print("\nsaturation: throughput by load (jobs/h, mean of 9 runs)")
loads = sorted(GRID + OFF)
print("  " + f"{'policy':18s}" + "".join(f"{L:>7.1f}" for L in loads))
for kind, p in ROWS:
    print("  " + f"{p:18s}" + "".join(f"{mean(kind, p, L, 'throughput'):7.1f}" for L in loads))
print("  steady response (min)")
for kind, p in ROWS:
    print("  " + f"{p:18s}" + "".join(f"{mean(kind, p, L, 'steady_response'):7.0f}" for L in loads))

print("\npaper claims at every load 0.4-1.4:")
order_ok = []
for L in loads:
    tp = [mean(kk, p, L, "throughput") for kk, p in ROWS[:4]]
    rs = [mean(kk, p, L, "steady_response") for kk, p in ROWS[:4]]
    t, lb = mean("prof", "mpr+memrss-w", L, "throughput"), mean("native", "mpr+zacarias-past", L, "throughput")
    tr, lr = (mean("prof", "mpr+memrss-w", L, "steady_response"),
              mean("native", "mpr+zacarias-past", L, "steady_response"))
    a = runs("prof", "mpr+memrss-w", L, "throughput")
    b = runs("native", "request", L, "throughput")
    ar = runs("prof", "mpr+memrss-w", L, "steady_response")
    br = runs("native", "request", L, "steady_response")
    g = [a[x] / b[x] for x in a]
    s = [br[x] / ar[x] for x in ar]
    print(f"  load {L}: 4-row throughput order {'holds' if tp == sorted(tp) else 'BROKEN'} "
          f"({', '.join(f'{x:.1f}' for x in tp)}); response order {'holds' if rs == sorted(rs, reverse=True) else 'BROKEN'}; "
          f"TARE vs look-back jobs/h {t:.1f} vs {lb:.1f}, response {tr:.0f} vs {lr:.0f} min "
          f"({'TARE' if tr < lr else 'look-back'} sooner); TARE/peak paired gain {min(g):.2f}-{max(g):.2f}, "
          f"speedup {min(s):.2f}-{max(s):.2f}")

# ---- decomposition at the off-grid loads
print("\nLittle's-law decomposition (relative to exact peak allocation):")
for L in [0.7, 0.8, 1.4]:
    Xb, ub = mean("native", "request", L, "throughput"), mean("native", "request", L, "steady_reserved")
    eb = mean("native", "request", L, "steady_resident") / ub
    Db = mean("native", "request", L, "steady_resident") / Xb
    print(f"  load {L}")
    for kind, p in ROWS:
        X, u = mean(kind, p, L, "throughput"), mean(kind, p, L, "steady_reserved")
        res = mean(kind, p, L, "steady_resident")
        e, D = res / u, res / X
        print(f"    {p:18s} X {X / Xb:.3f} = u {u / ub:.3f} x eta {e / eb:.3f} x 1/D {Db / D:.3f}  (u {u:.3f}, eta {e:.3f})")

# ---- conformal coverage at every estimate offset
cov = collections.defaultdict(dict)
for r in csv.DictReader(open(os.path.join(V9, "sigm", "coverage_by_offset.csv"))):
    cov[int(r["est_offset"])][r["workload"]] = float(r["need_prof"])
print("\nleave-one-out margin coverage by estimate offset (need_prof; guarantee (floor(q(m-1))+1)/(m+1)):")
for q in [0.7, 0.8, 0.9, 0.95, 1.0]:
    for o in sorted(cov):
        need = cov[o]
        n, m = len(need), len(need) - 1
        miss, mar = [], []
        for w, v in need.items():
            mg = float(np.quantile([x for kk, x in need.items() if kk != w], q))
            mar.append(mg)
            if v > mg:
                miss.append(w)
        gte = (math.floor(q * (m - 1) + 1e-9) + 1) / (m + 1)
        print(f"  q {q:.2f} offset {o}: guarantee {100 * gte:.1f}%, observed {n - len(miss)}/{n} "
              f"({100 * (n - len(miss)) / n:.1f}%), mean margin {100 * np.mean(mar):.2f}% of peak, uncovered {sorted(miss)}")
print("  needs above 2.5% of peak, by offset:")
for o in sorted(cov):
    print(f"    offset {o}: " + ", ".join(f"{w} {100 * v:.1f}%" for w, v in sorted(cov[o].items(), key=lambda x: -x[1])
                                          if v > 0.025))

# ---- kills and the margin sweep, for the 'Response-time gap' and 'Tail cost' paragraphs
print("\nmargin quantile sweep (TARE, load 0.8, 9 runs):")
for r in csv.DictReader(open(os.path.join(V9, "sigm", "margin_sweep.csv"))):
    print(f"  q {float(r['margin_q']):.2f}: {float(r['throughput']):.1f} jobs/h "
          f"[{float(r['thr_min']):.1f}, {float(r['thr_max']):.1f}], response {float(r['response']):.0f} min, "
          f"kills {float(r['kills']):.1f}, wasted {float(r['wasted_core_h']):.0f} core-h")
kb = collections.defaultdict(lambda: collections.defaultdict(dict))   # q -> workload -> offset -> kills
for r in csv.DictReader(open(os.path.join(V9, "sigm", "kills_by_workload.csv"))):
    kb[float(r["margin_q"])][r["workload"]][int(r["est_offset"])] = float(r["kills_per_sim"])
print("\nkills per simulation by workload (TARE, load 0.8; mean of 3 seeds per offset, offsets 0/1/2 -> mean):")
for q in sorted(kb):
    tot = sum(sum(d.values()) / 3 for d in kb[q].values())
    print(f"  q {q:.2f} (total {tot:.1f}):")
    for w, d in sorted(kb[q].items(), key=lambda x: -sum(x[1].values())):
        m = sum(d.get(o, 0.0) for o in range(3)) / 3
        print(f"    {w:18s} {' / '.join(f'{d.get(o, 0.0):5.1f}' for o in range(3))} -> {m:5.1f} ({100 * m / tot:.0f}%)")
