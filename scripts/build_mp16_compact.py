"""Build the compact copy of G3's MP16 index (PCA + float16), resumable per chunk.

    python scripts/build_mp16_compact.py              # 512 dims: ~4.2 GB next to g3.index
    python scripts/build_mp16_compact.py --dim 768

1. PCA fitted on ~200k rows (200 contiguous runs at random places), saved as
   g3_pca<dim>.npz (mean, comps).
2. Every row projected to <dim> float16 coordinates, chunk by chunk, into
   g3_compact<dim>.partial.npy; progress is saved after each chunk, so a
   re-run continues where it stopped. Renamed to g3_compact<dim>.npy at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from geolocate.mp16 import compact_paths, fit_pca, g3_dir, open_index, project


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=65536)
    ap.add_argument("--sample", type=int, default=200_000)
    args = ap.parse_args()

    index = open_index(g3_dir() / "g3.index")
    pca_file, out = compact_paths(args.dim)
    if out.exists():
        print(f"{out} already exists")
        return
    if not pca_file.exists():
        t0 = time.time()
        mean, comps = fit_pca(index, args.dim, args.sample)
        tmp = pca_file.with_name(pca_file.stem + ".tmp.npz")
        np.savez(tmp, mean=mean, comps=comps)
        os.replace(tmp, pca_file)
        print(f"PCA {args.dim} fitted in {time.time() - t0:.0f} s", flush=True)
    with np.load(pca_file) as f:
        mean, comps = f["mean"], f["comps"]

    partial = out.with_name(out.stem + ".partial.npy")
    prog = out.with_name(out.stem + ".progress.json")
    start = json.loads(prog.read_text())["next_row"] if prog.exists() and partial.exists() else 0
    mode = "r+" if start else "w+"
    vec = np.lib.format.open_memmap(partial, mode=mode, dtype=np.float16, shape=(len(index), args.dim))
    t0 = time.time()
    for lo in range(start, len(index), args.chunk):
        hi = min(lo + args.chunk, len(index))
        vec[lo:hi] = project(index[lo:hi], mean, comps)
        vec.flush()
        prog.write_text(json.dumps({"next_row": hi}))
        done = hi - start
        print(f"{time.strftime('%H:%M:%S')} {hi:,}/{len(index):,} rows ({done / max(time.time() - t0, 1e-9) / 1e3:.0f}k rows/s)", flush=True)
    del vec
    os.replace(partial, out)
    prog.unlink(missing_ok=True)
    print(f"wrote {out} ({out.stat().st_size / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()
