"""Find each test photo's top-50 neighbours among the 4.1M MP16 Flickr photos.

Needs the files from scripts/download_mp16.py (g3.pth, g3.index; coordinates
need the gated MP16-Pro metadata CSV).

    python scripts/cache_mp16.py encode --data data/im2gps3k data/im2gps data/osv5m_sample
    python scripts/cache_mp16.py search --data data/im2gps3k data/im2gps data/osv5m_sample
    python scripts/cache_mp16.py check                       # agreement with G3's own neighbours

encode: G3 query vectors -> <data>/g3_queries.npy (resumable, saved per batch).
search: one pass over the 38 GB index for all photos of all sets at once
        (resumable: the running top-k is saved every few chunks), then
        <data>/mp16_neighbours.jsonl, one line per photo:
            {"id", "rows": [...], "sims": [...], "latlon": [[lat, lon], ...] (if the metadata is there)}
check:  top-5 overlap with I_g3_im2gps3k.npy (G3's own top-20 neighbours for
        im2gps3k, from G3-checkpoint) and, with the metadata, how often the
        neighbours sit near the true location compared with chance.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from geolocate.mp16 import G3Encoder, g3_dir, latlon_table, open_index, search

K = 50


def encode(data: Path, encoder, batch: int = 32) -> np.ndarray:
    labels = pd.read_csv(data / "labels.csv", dtype={"id": str})
    parts = data / "g3_queries_parts"
    parts.mkdir(exist_ok=True)
    starts = list(range(0, len(labels), batch))
    t0 = time.time()
    for n, s in enumerate(starts):
        f = parts / f"{s:07d}_{batch}.npy"
        if f.exists():
            continue
        ims = [Image.open(data / "images" / f"{i}.jpg") for i in labels.id[s : s + batch]]
        vec = encoder.embed(ims)
        for im in ims:
            im.close()
        np.save(f.with_name(f.stem + ".tmp.npy"), vec)
        f.with_name(f.stem + ".tmp.npy").replace(f)
        print(f"{time.strftime('%H:%M:%S')} {data.name}: batch {n + 1}/{len(starts)} ({time.time() - t0:.0f} s)", flush=True)
    q = np.concatenate([np.load(parts / f"{s:07d}_{batch}.npy") for s in starts])
    np.save(data / "g3_queries.npy", q)
    return q


def coordinates(rows: np.ndarray) -> np.ndarray | None:
    """(…, 2) lat/lon of index rows from the MP16-Pro metadata, or None if it isn't downloaded."""
    ll = latlon_table()
    return None if ll is None else ll[rows]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["encode", "search", "check"])
    ap.add_argument("--data", nargs="+", type=Path, default=[Path("data/im2gps3k"), Path("data/im2gps"), Path("data/osv5m_sample")])
    ap.add_argument("--rows", type=int, default=None, help="search only the first N index rows (a partly downloaded index)")
    args = ap.parse_args()

    if args.step == "encode":
        enc = G3Encoder()
        for d in args.data:
            q = encode(d, enc)
            print(f"{d}: {q.shape} query vectors", flush=True)

    elif args.step == "search":
        qs = [np.load(d / "g3_queries.npy") for d in args.data]
        index = open_index(g3_dir() / "g3.index", args.rows)
        tag = "full" if args.rows is None else f"rows{len(index)}"
        state = g3_dir() / f"search_state_{tag}.npz"

        def progress(row, total, secs, done):
            if (row // 32768) % 20 == 0 or row == total:
                print(f"{time.strftime('%H:%M:%S')} {row:,}/{total:,} rows ({done / max(secs, 1e-9) / 1e3:.0f}k rows/s)", flush=True)

        ids, sims = search(index, np.concatenate(qs), K, state=state, progress=progress)
        latlon = coordinates(ids)
        at = 0
        for d, q in zip(args.data, qs):
            labels = pd.read_csv(d / "labels.csv", dtype={"id": str})
            out = d / ("mp16_neighbours.jsonl" if args.rows is None else f"mp16_neighbours_{tag}.jsonl")
            with out.open("w") as f:
                for n, img_id in enumerate(labels.id):
                    row = {"id": img_id, "rows": ids[at + n].tolist(), "sims": np.round(sims[at + n], 5).tolist()}
                    if latlon is not None:
                        row["latlon"] = np.round(latlon[at + n], 6).tolist()
                    f.write(json.dumps(row) + "\n")
            at += len(q)
            print(f"wrote {out}" + ("" if latlon is not None else " (no coordinates: MP16-Pro metadata missing)"), flush=True)

    else:
        check(args)


def check(args) -> None:
    """Our neighbours vs G3's own (I_g3_im2gps3k.npy, rows in im2gps3k_places365.csv order)."""
    g3 = np.load(g3_dir() / "I_g3_im2gps3k.npy")
    order = pd.read_csv(g3_dir() / "im2gps3k_places365.csv").IMG_ID.str.replace(r"\.jpg$", "", regex=True).tolist()
    d = Path("data/im2gps3k")
    name = "mp16_neighbours.jsonl" if args.rows is None else f"mp16_neighbours_rows{args.rows}.jsonl"
    ours = {r["id"]: r for r in map(json.loads, (d / name).read_text().splitlines())}
    lim = args.rows or np.inf
    overlap, top1, used = [], [], 0
    for n, img_id in enumerate(order):
        theirs = [int(i) for i in g3[n] if i < lim][:5]  # with a prefix, compare only rows we searched
        if len(theirs) < 5 or img_id not in ours:
            continue
        used += 1
        mine = ours[img_id]["rows"][:5]
        overlap.append(len(set(mine) & set(theirs)) / 5)
        top1.append(mine[0] == theirs[0])
    print(f"{used} photos compared ({'full index' if args.rows is None else f'first {args.rows:,} rows only'})")
    print(f"top-5 overlap with G3's own neighbours: mean {np.mean(overlap):.1%}, all 5 same in {np.mean(np.array(overlap) == 1):.1%}")
    print(f"same top-1 neighbour: {np.mean(top1):.1%}")
    near_truth(args.data if args.rows is None else [d])


def near_truth(datas, n_random: int = 200, seed: int = 0) -> None:
    """How often the neighbours sit near the true location, against random MP16 photos (chance)."""
    from geolocate.same_place import cross_km

    table = latlon_table()
    if table is None:
        print("near the truth: skipped (no MP16-Pro metadata)")
        return
    rand = table[np.random.default_rng(seed).integers(0, len(table), n_random)]
    for d in datas:
        f = d / "mp16_neighbours.jsonl"
        if not f.exists():
            continue
        labels = pd.read_csv(d / "labels.csv", dtype={"id": str}).set_index("id")
        recs = [json.loads(line) for line in f.read_text().splitlines()]
        if "latlon" not in recs[0]:
            continue
        truth = labels.loc[[str(r["id"]) for r in recs], ["latitude", "longitude"]].to_numpy(float)
        top1 = np.array([cross_km(t[None], np.array(r["latlon"][:1]))[0, 0] for t, r in zip(truth, recs)])
        any50 = np.array([(cross_km(t[None], np.array(r["latlon"]))[0] <= 25).any() for t, r in zip(truth, recs)])
        chance = cross_km(truth, rand)
        print(f"{d.name}: top-1 neighbour within 25 km {np.mean(top1 <= 25):.1%} (random MP16 photo {np.mean(chance <= 25):.1%}), "
              f"within 200 km {np.mean(top1 <= 200):.1%} (random {np.mean(chance <= 200):.1%}); "
              f"any of the top 50 within 25 km {np.mean(any50):.1%}; median top-1 {np.median(top1):,.0f} km (random {np.median(chance):,.0f} km)")


if __name__ == "__main__":
    main()
