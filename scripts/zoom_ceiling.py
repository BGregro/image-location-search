"""Ceiling check for exact-place zoom: are there Mapillary photos near the truth at all?

Matching a photo to the *exact same place* (MegaLoc) only helps if, among the
Mapillary photos fetched around one of `auto`'s guesses, one was taken close
to where the test photo was. This needs no model, only photo positions:

    python scripts/zoom_ceiling.py --data data/osv5m_sample --limit 200

For each photo and each of auto's top guesses (from zoom_candidates.jsonl) it
fetches every photo the API returns for the guess's box (dense tiles, up to
`--per-tile` photos each, 1024 px thumbnail urls so the cache is reused by the
full run) and reports in how many test photos some fetched photo lies within
100 m / 500 m of the true position:

- "fetched": any photo in the guesses' boxes (what a perfect matcher could reach)
- "sampled": any of the `--per-guess` photos actually embedded per guess
- "truth in box": the true position lies inside a guess's box at all
- "coverage": Mapillary has a photo within 100 / 500 m of the truth, regardless of the guesses

The leakage guard applies throughout: each photo's own image and capture
sequence are left out.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from geolocate.mapillary import MapillaryClient, neighbourhood_box, spread_sample, split_box

RADII_M = (100, 500)


def dist_m(lat, lon, pts) -> np.ndarray:
    """Distances in metres from (lat, lon) to (n, 2) points."""
    if len(pts) == 0:
        return np.zeros(0)
    p = np.radians(np.asarray(pts, dtype=np.float64))
    la, lo = np.radians(lat), np.radians(lon)
    a = np.sin((p[:, 0] - la) / 2) ** 2 + np.cos(la) * np.cos(p[:, 0]) * np.sin((p[:, 1] - lo) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def in_box(lat, lon, box) -> bool:
    x0, y0, x1, y1 = box
    return x0 <= lon <= x1 and y0 <= lat <= y1


def check_one(client, row, truth, args) -> dict:
    t_lat, t_lon = truth
    ex_ids = (row["id"],) if row["id"].isdigit() else ()
    ex_seq = (client.sequence_of(row["id"]),) if ex_ids else ()
    out = {"id": row["id"], "kind": row["kind"], "truth_in_box": False, "truncated_tiles": 0, "tiles": 0,
           "fetched_min_m": np.inf, "sampled_min_m": np.inf, "n_fetched": 0}
    for g in row["guesses"][: args.guesses]:
        box = neighbourhood_box(g["lat"], g["lon"], args.half_deg)
        out["truth_in_box"] |= in_box(t_lat, t_lon, box)
        for tile in split_box(box):  # fills the cache that all_nearby() reads
            out["tiles"] += 1
            out["truncated_tiles"] += len(client.in_box(tile)) >= args.per_tile
        photos = client.all_nearby(g["lat"], g["lon"], args.half_deg, ex_ids, ex_seq)
        sampled = spread_sample(photos, g["lat"], g["lon"], args.per_guess, args.max_per_sequence)
        out["n_fetched"] += len(photos)
        for key, ps in (("fetched_min_m", photos), ("sampled_min_m", sampled)):
            d = dist_m(t_lat, t_lon, [[p.lat, p.lon] for p in ps])
            if len(d):
                out[key] = min(out[key], float(d.min()))
    # Coverage near the truth, whatever the guesses were (a small box: ~1 km).
    near = [p for p in client.in_box(neighbourhood_box(t_lat, t_lon, 0.005)) if p.id not in ex_ids and p.sequence not in ex_seq]
    d = dist_m(t_lat, t_lon, [[p.lat, p.lon] for p in near])
    out["coverage_min_m"] = float(d.min()) if len(d) else np.inf
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/osv5m_sample")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--guesses", type=int, default=2)
    ap.add_argument("--half-deg", type=float, default=0.05)
    ap.add_argument("--per-guess", type=int, default=150)
    ap.add_argument("--max-per-sequence", type=int, default=3)
    ap.add_argument("--per-tile", type=int, default=2000)
    ap.add_argument("--out", default="results/zoom_megaloc")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    labels = pd.read_csv(data / "labels.csv", dtype={"id": str}).set_index("id")
    rows = [json.loads(x) for x in (data / "zoom_candidates.jsonl").read_text().splitlines() if x.strip()][: args.limit]
    client = MapillaryClient(thumb_size=1024, per_tile=args.per_tile)

    def run(r):
        lab = labels.loc[r["id"]]
        return check_one(client, r, (float(lab.latitude), float(lab.longitude)), args)

    with ThreadPoolExecutor(4) as pool:
        res = pd.DataFrame(list(tqdm(pool.map(run, rows), total=len(rows), desc=f"ceiling on {data.name}")))

    n = len(res)
    pct = lambda mask: f"{100 * mask.mean():.1f}%"  # noqa: E731
    md = [f"# Ceiling check for exact-place zoom: {data.name}", "",
          f"{n} photos, auto's top {args.guesses} guesses, boxes of ±{args.half_deg}° (~{args.half_deg * 222:.0f} km across), "
          f"up to {args.per_tile} photos per tile, {args.per_guess} sampled per guess (≤{args.max_per_sequence} per sequence). "
          "Each photo's own image and capture sequence excluded.", "",
          "| Share of test photos with a Mapillary photo ... | ≤100 m | ≤500 m |", "|---|---|---|"]
    for label, col in [("among all photos fetched around the top guesses", "fetched_min_m"),
                       (f"among the {args.per_guess} sampled per guess", "sampled_min_m"),
                       ("anywhere near the truth (coverage, ignoring guesses)", "coverage_min_m")]:
        md.append(f"| {label} | {pct(res[col] <= 100)} | {pct(res[col] <= 500)} |")
    md += ["", f"- True position inside a guess's box: {pct(res.truth_in_box)}",
           f"- Photos fetched per test photo (all guesses): median {int(res.n_fetched.median())}",
           f"- Tiles that hit the {args.per_tile}-photo limit (so the fetch is incomplete there): "
           f"{int(res.truncated_tiles.sum())} of {int(res.tiles.sum())}"]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"ceiling_{data.name}_top{args.guesses}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    res.to_csv(out / f"ceiling_{data.name}_top{args.guesses}.csv", index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()
