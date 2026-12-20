"""Check the compact MP16 index against the full scan, and time it.

    python scripts/check_mp16_compact.py --dim 512

1. Searches the cached G3 query vectors of every set (one pass for all photos)
   with the compact index + exact rescoring, and writes
   <data>/mp16_neighbours_compact<dim>.jsonl (same format as mp16_neighbours.jsonl).
2. Compares with the full scan's mp16_neighbours.jsonl: top-5 and top-50 overlap.
3. Times one photo and a batch of 14 (search only; models not included), and
   reports the process's peak RAM.

Then: python scripts/eval_mp16_rerank.py --neighbours mp16_neighbours_compact512.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from geolocate.mp16 import CompactIndex, g3_dir, latlon_table, open_index


def peak_ram_gb() -> float:
    """Peak working set of this process (Windows), or max RSS elsewhere, in GB."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                               "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        f = k32.K32GetProcessMemoryInfo
        f.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        f.restype = wintypes.BOOL
        if not f(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return c.PeakWorkingSetSize / 1e9
    except (AttributeError, OSError):
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--shortlist", type=int, default=1000)
    ap.add_argument("--data", nargs="+", type=Path, default=[Path("data/im2gps3k"), Path("data/im2gps"), Path("data/osv5m_sample")])
    args = ap.parse_args()

    exact = open_index(g3_dir() / "g3.index")
    t0 = time.time()
    ci = CompactIndex(args.dim)
    print(f"compact index loaded in {time.time() - t0:.1f} s ({ci.vectors.nbytes / 1e9:.1f} GB in RAM)", flush=True)
    qs = {d: np.load(d / "g3_queries.npy") for d in args.data}

    q1 = qs[args.data[0]][:1]
    q14 = qs[args.data[0]][1:15]
    for name, q in (("1 photo", q1), ("14 photos", q14)):
        t0 = time.time()
        ci.search(exact, q, 50, args.shortlist)
        dt = time.time() - t0
        print(f"search, {name}: {dt:.1f} s ({dt / len(q):.2f} s per photo)", flush=True)
    ram14 = peak_ram_gb()
    print(f"peak RAM after the single-photo and 14-photo searches: {ram14:.1f} GB", flush=True)

    allq = np.concatenate(list(qs.values()))
    t0 = time.time()
    ids, sims = ci.search(exact, allq, 50, args.shortlist)
    dt = time.time() - t0
    print(f"search, all {len(allq):,} photos in one pass: {dt:.0f} s ({dt / len(allq):.3f} s per photo)", flush=True)
    latlon = latlon_table()
    report = {"dim": args.dim, "shortlist": args.shortlist, "batch_seconds_per_photo": dt / len(allq), "peak_ram_gb_after_14": ram14}
    at = 0
    for d, q in qs.items():
        labels = pd.read_csv(d / "labels.csv", dtype={"id": str})
        out = d / f"mp16_neighbours_compact{args.dim}.jsonl"
        full = {r["id"]: r["rows"] for r in map(json.loads, (d / "mp16_neighbours.jsonl").read_text().splitlines())}
        o5, o50, t1 = [], [], []
        with out.open("w") as f:
            for n, img_id in enumerate(labels.id):
                rows = ids[at + n]
                row = {"id": img_id, "rows": rows.tolist(), "sims": np.round(sims[at + n], 5).tolist()}
                if latlon is not None:
                    row["latlon"] = np.round(latlon[rows], 6).tolist()
                f.write(json.dumps(row) + "\n")
                ref = full[str(img_id)]
                o5.append(len(set(rows[:5].tolist()) & set(ref[:5])) / 5)
                o50.append(len(set(rows.tolist()) & set(ref[:50])) / 50)
                t1.append(rows[0] == ref[0])
        at += len(q)
        report[d.name] = {"top5_overlap": float(np.mean(o5)), "top50_overlap": float(np.mean(o50)), "same_top1": float(np.mean(t1))}
        print(f"{d.name}: overlap with the full scan: top-5 {np.mean(o5):.1%}, top-50 {np.mean(o50):.1%}, same top-1 {np.mean(t1):.1%}; wrote {out}")
    report["peak_ram_gb"] = peak_ram_gb()
    print(f"peak RAM of this process, including the {len(allq):,}-photo batch: {report['peak_ram_gb']:.1f} GB")
    Path("results/mp16_fast").mkdir(parents=True, exist_ok=True)
    Path(f"results/mp16_fast/check_compact{args.dim}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
