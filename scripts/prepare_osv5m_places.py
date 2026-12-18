"""Download "places": groups of 5 OSV-5M test photos taken at nearly the same spot.

OSV-5M photos come from Mapillary "sequences": someone walking or driving
while their camera takes a photo every few metres. Several test photos from
one sequence that lie within `--max-spread-km` of each other are a realistic
stand-in for "I have several photos of the same place".

Each place keeps its 5 photos in a random order. Evaluation uses photo 1's
true position as the answer and adds photos 2..5 one at a time.

Places are split into a tuning set (used to choose the fusion settings) and a
test set (only used to report results), with no sequence in both.

    python scripts/prepare_osv5m_places.py            # 300 places = 1,500 photos, ~3 min

Output:
    data/osv5m_places/images/<id>.jpg
    data/osv5m_places/labels.csv  (place, photo, split, id, latitude, longitude, country, sequence)
"""

from __future__ import annotations

import argparse
import random
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfFileSystem, hf_hub_download
from tqdm import tqdm

from geolocate.retrieval import pairwise_km

REPO = "osv5m/osv5m"
ZIPS = [f"images/test/{i:02d}.zip" for i in range(5)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--places", type=int, default=300)
    ap.add_argument("--tune", type=int, default=100, help="how many of the places go to the tuning set")
    ap.add_argument("--photos", type=int, default=5, help="photos per place")
    ap.add_argument("--max-spread-km", type=float, default=5.0, help="all photos of a place lie within this distance")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/osv5m_places")
    ap.add_argument(
        "--exclude", default="data/osv5m_sample/labels.csv", help="skip sequences of photos in this labels.csv, if it exists"
    )
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(hf_hub_download(REPO, "test.csv", repo_type="dataset"), dtype={"id": str})

    fs = HfFileSystem()
    where = {}  # id -> (zip path, member name)
    for zp in ZIPS:
        with fs.open(f"datasets/{REPO}/{zp}", "rb") as f:
            for name in zipfile.ZipFile(f).namelist():
                if name.endswith(".jpg"):
                    where[Path(name).stem] = (zp, name)
    labels = labels[labels.id.isin(where)]
    skip_seq: set = set()
    if args.exclude and Path(args.exclude).exists():
        ex = set(pd.read_csv(args.exclude, dtype={"id": str}).id)
        skip_seq = set(labels[labels.id.isin(ex)].sequence)

    rng = random.Random(args.seed)
    groups = [(s, g) for s, g in labels.groupby("sequence") if len(g) >= args.photos and s not in skip_seq]
    rng.shuffle(groups)
    chosen = []
    for seq, g in groups:
        g = g.sample(frac=1, random_state=rng.randrange(2**31))
        # Greedy: start at a random photo, keep the photos closest to it, check the spread.
        d0 = pairwise_km(g[["latitude", "longitude"]].to_numpy())[0]
        pick = g.iloc[np.argsort(d0, kind="stable")[: args.photos]]
        if pairwise_km(pick[["latitude", "longitude"]].to_numpy()).max() <= args.max_spread_km:
            chosen.append(pick.sample(frac=1, random_state=rng.randrange(2**31)))
        if len(chosen) == args.places:
            break
    print(f"{len(groups)} sequences with {args.photos}+ photos; picked {len(chosen)} places")

    rows = []
    for p, g in enumerate(chosen):
        for k, (_, r) in enumerate(g.iterrows(), 1):
            rows.append(
                {
                    "place": p,
                    "photo": k,
                    "split": "tune" if p < args.tune else "test",
                    "id": r.id,
                    "latitude": r.latitude,
                    "longitude": r.longitude,
                    "country": r.country,
                    "sequence": r.sequence,
                }
            )
    df = pd.DataFrame(rows)

    by_zip: dict[str, list] = {}
    for i in df.id:
        by_zip.setdefault(where[i][0], []).append(i)
    with tqdm(total=len(df), desc="downloading") as bar:
        for zp, ids in by_zip.items():
            with fs.open(f"datasets/{REPO}/{zp}", "rb", block_size=2**20) as f:
                z = zipfile.ZipFile(f)
                for i in ids:
                    dest = out / "images" / f"{i}.jpg"
                    if not dest.exists():
                        dest.write_bytes(z.read(where[i][1]))
                    bar.update()
    df.to_csv(out / "labels.csv", index=False)
    print(f"Wrote {len(df)} photos of {len(chosen)} places to {out}")


if __name__ == "__main__":
    main()
