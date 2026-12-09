"""Cost of the allocation-size limits (Limitations "Allocation-size coverage"): how much memory sits in blocks the
Site Runtime leaves to glibc (< 64 KB, MPR_MIN) and in blocks outside the placement plan (< 256 KiB).

Two measures, both from existing profiles (no program runs):
  A. Resident data over time (all 29 workloads). TARE's profiling run (v9 tare/prof/<w>/prof-k) has the native
     profile, whose blocks file lists every block >= 64 KB with its birth and death (microseconds since start-up)
     and its resident bytes at death, and the 5 ms monitor of the same run (data_bytes = anonymous RSS less the
     allocator's free bytes). At each sample, the live blocks' resident bytes by band (>= 256 KiB; 64 KB - 256 KiB)
     against data_bytes; the rest is blocks < 64 KB plus anonymous memory outside malloc (stacks, .bss, the
     program's own mmaps). Shares at the data peak and of memory-time (sum over samples); median over 3 runs.
  B. Heap memory-time by block size (the 23 non-LLM workloads, Pin -sites v3 profile at the cluster's input). Blocks
     >= 64 KB from the blocks file (touched bytes x lifetime); blocks < 64 KB from the per-site totals less those
     blocks (mean touched bytes per block x summed lifetime: exact when a site's small blocks share one size).
     Lifetimes in Pin's clock (memory references). This splits A's rest into small heap blocks and the rest.

  python size_coverage.py   -> data/tare/v9/sizes/size_coverage.{csv,txt}
"""
import glob
import os

import numpy as np
import pandas as pd

V = os.path.expanduser("~/memprint-data/2026-12-08-v9")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/tare/v9/sizes")
MIN, PLAN = 65536, 256 * 1024
PIN = {"2mm": "2mm-LARGE", "atax": "atax-LARGE", "cc1": "cc1-large", "darknet": "darknet-alexnet",
       "gap-bfs": "gap-bfs-18", "gap-cc": "gap-cc-18", "gap-pr": "gap-pr-18", "gap-sssp": "gap-sssp-18",
       "gemm": "gemm-LARGE", "hpccg": "hpccg-64", "jacobi-2d": "jacobi-2d-LARGE", "kripke": "kripke-16",
       "lua": "lua-1", "lulesh": "lulesh-60", "minife": "minife-80", "minivite": "miniVite-32768",
       "npb-cg": "npb-cg-A", "npb-is": "npb-is-A", "npb-mg": "npb-mg-W", "perl": "perl-1", "python": "python-1",
       "quicksilver": "quicksilver-100000", "sqlite": "sqlite-1"}


def native(w):
    out = []
    for k in (1, 2, 3):
        mon = f"{V}/tare/prof/{w}/prof-{k}.monitor.csv"
        bf = glob.glob(f"{V}/tare/prof/{w}/prof-{k}.prof/*_blocks.csv")
        if not os.path.exists(mon) or not bf:
            continue
        m = pd.read_csv(mon).dropna()
        b = pd.read_csv(max(bf, key=os.path.getsize))   # the program's (a wrapper's bash and dirname have none)
        t = m.seconds.to_numpy() * 1e6
        data = m.data_bytes.to_numpy(float)
        live = (b.born.to_numpy()[None, :] <= t[:, None]) & (t[:, None] < b.died.to_numpy()[None, :])
        res = b.touched.to_numpy(float)
        big = live @ (res * (b["size"].to_numpy() >= PLAN))
        mid = live @ (res * (b["size"].to_numpy() < PLAN))
        tracked = np.minimum(big + mid, data)
        scale = np.divide(tracked, big + mid, out=np.ones_like(data), where=big + mid > 0)
        big, mid = big * scale, mid * scale
        rest = data - big - mid
        d0 = data[:-1] if len(data) > 1 else data   # the last sample is at exit, after the program freed its blocks
        p = int(np.argmax(d0 >= 0.999 * d0.max()))   # the first sample at the peak
        mt = data.sum()
        out.append(dict(peak_mb=data[p] / 2**20, peak_plan=big[p] / data[p], peak_mid=mid[p] / data[p],
                        peak_rest=rest[p] / data[p], mt_plan=big.sum() / mt, mt_mid=mid.sum() / mt,
                        mt_rest=rest.sum() / mt, blocks=len(b)))
    return pd.DataFrame(out).median().to_dict() if out else None


def pin_mt(w):
    d = f"{V}/corpus-sites-v3/{PIN[w]}"
    sf, bf = glob.glob(f"{d}/*_sites.csv"), glob.glob(f"{d}/*_blocks.csv")
    if not sf:
        return None
    s = pd.read_csv(sf[0]).set_index("site")
    b = pd.read_csv(bf[0]) if bf else pd.DataFrame(columns=["site", "size", "born", "died", "touched"])
    b["life"] = (b.died - b.born).clip(lower=0).astype(float)
    b["mt"] = b.touched.astype(float) * b.life
    g = b.groupby("site").agg(big_n=("size", "size"), big_touched=("touched", "sum"), big_life=("life", "sum"))
    s = s.join(g, how="left").fillna(0)
    n = (s["count"] - s.big_n).clip(lower=0)
    touched = (s.touched - s.big_touched).clip(lower=0)
    life = (s.lifetime - s.big_life).clip(lower=0)
    small_mt = float(np.where(n > 0, touched / n.where(n > 0, 1) * life, 0).sum())
    mid_mt = float(b.mt[b["size"] < PLAN].sum())
    plan_mt = float(b.mt[b["size"] >= PLAN].sum())
    tot = small_mt + mid_mt + plan_mt
    tb = float(s.touched.sum())
    return dict(heap_mt_small=small_mt / tot, heap_mt_mid=mid_mt / tot, heap_mt_plan=plan_mt / tot,
                heap_touched_small=float(touched.sum()) / tb if tb else np.nan,
                small_blocks=float(n.sum()), sites=len(s))


def main():
    rows = []
    for d in sorted(glob.glob(f"{V}/tare/prof/*/")):
        w = d.rstrip("/").split("/")[-1]
        a = native(w)
        if a is None:
            continue
        r = dict(workload=w, **a)
        if w in PIN:
            r.update(pin_mt(w) or {})
        rows.append(r)
    D = pd.DataFrame(rows).set_index("workload")
    os.makedirs(OUT, exist_ok=True)
    D.to_csv(f"{OUT}/size_coverage.csv")
    pd.set_option("display.width", 250)
    lines = ["A. resident data (anon RSS less allocator free bytes) by band, TARE's profiling run (median of 3)",
             "   plan = blocks >= 256 KiB; mid = 64 KB-256 KiB (runtime, outside the plan); rest = blocks < 64 KB + "
             "anonymous memory outside malloc",
             "B. heap memory-time by block size (Pin -sites v3, cluster input); small = blocks < 64 KB", "",
             D.drop(columns=["blocks"]).round(3).sort_values("peak_rest").to_string(), ""]
    for col in ["peak_rest", "peak_mid", "mt_rest", "mt_mid", "heap_mt_small", "heap_mt_mid"]:
        x = D[col].dropna()
        lines.append(f"{col:15} median {x.median():.3f}  mean {x.mean():.3f}  max {x.max():.3f} ({x.idxmax()})  "
                     f"n={len(x)}")
    for col in [("peak", "below 256 KiB"), ("mt", "below 256 KiB")]:
        x = D[f"{col[0]}_rest"] + D[f"{col[0]}_mid"]
        lines.append(f"{col[0]}: {col[1]} (rest + mid): median {x.median():.3f}, max {x.max():.3f} ({x.idxmax()})")
    x = D.heap_mt_small + D.heap_mt_mid
    lines.append(f"heap memory-time below 256 KiB: median {x.median():.3f}, max {x.max():.3f} ({x.idxmax()})")
    lines.append("")
    lines.append(D.loc[["sqlite", "perl", "lua", "python", "cc1"]].drop(columns=["blocks"]).round(3).to_string())
    txt = "\n".join(lines)
    open(f"{OUT}/size_coverage.txt", "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
