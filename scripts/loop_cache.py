"""Shared caches of the improvement loop: data/loop/base_<set>.npz for dev, osv and im2gps.

    python scripts/loop_cache.py [set ...]

Per photo: truth, auto's inputs (router, street neighbours, GeoCLIP points, StreetCLIP countries),
the G3 query vector and its 1,000 nearest MP16 photos (rows and exact similarities).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import loop_score as S
from geolocate.mp16 import CompactIndex, g3_dir, latlon_table, open_index

OUT = S.ROOT / "data/loop"


def build(name: str, ids: list[str], folder: Path, k: int = 1000) -> dict:
    lab = pd.read_csv(folder / "labels.csv", dtype={"id": str})
    row = {i: n for n, i in enumerate(lab.id)}
    cand = np.load(folder / "auto_candidates.npz")
    at = {str(i): n for n, i in enumerate(cand["ids"])}
    sel = np.array([at[i] for i in ids])
    q = np.load(folder / "g3_queries.npy")[[row[i] for i in ids]]
    ci, index, ll = CompactIndex(), open_index(g3_dir() / "g3.index"), latlon_table()
    rows, sims = [], []
    for lo in range(0, len(ids), 200):
        r, s = ci.search(index, q[lo:lo + 200], k, shortlist=3000, rescore_batch=50)
        rows.append(r), sims.append(s)
        print(name, lo + len(r), flush=True)
    t = lab.set_index("id").loc[ids]
    out = {k: cand[k][sel] for k in ("street_p", "nn_sims", "nn_latlon", "top_idx", "top_p", "country_p")}
    out |= {k: cand[k] for k in ("codes", "cc_idx", "gallery", "threshold")}
    rows = np.concatenate(rows)
    out |= {"ids": np.array(ids), "truth": t[["latitude", "longitude"]].to_numpy(float), "country": t.country.to_numpy(str),
            "q": q, "mp_rows": rows.astype(np.int32), "mp_sims": np.concatenate(sims), "mp_ll": ll[rows]}
    return out


if __name__ == "__main__":
    for name in sys.argv[1:] or ["im2gps", "osv", "dev"]:
        f = OUT / f"base_{name}.npz"
        if f.exists():
            continue
        folder = S.ROOT / "data" / S.SETS[name]
        ids = S.dev_ids() if name == "dev" else pd.read_csv(folder / "labels.csv", dtype={"id": str}).id.tolist()
        np.savez(f.with_suffix(".tmp.npz"), **build(name, ids, folder))
        f.with_suffix(".tmp.npz").replace(f)
