"""geolocate-place's evidence (method auto, grey masks) for the masked im2gps3k photos.

    python scripts/cache_masked_evidence.py      # ~5 s/photo on CPU, resumable (one file per batch)

scripts/eval_mask_fill.py kept only the top 5 guesses, but the confidence that
geolocate-place and geolocate-collection print needs the whole candidate cloud,
so this stores it: data/im2gps3k_people/evidence_grey/<first index>.npz. Photos
that are in a group of the same photographer and place also get a MegaLoc
descriptor (megaloc_grey.npz), so groups can be split into views as the
collection tool does. Only masked copies are read.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image

from eval_place_mp16 import make_groups


def load_rows(data: Path) -> list[dict]:
    with open(data / "labels.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def people_groups(rows) -> list[list[int]]:
    authors = np.array([r["id"].rsplit("_", 1)[1] for r in rows])
    truth = np.array([[float(r["latitude"]), float(r["longitude"])] for r in rows])
    return make_groups(authors, truth)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/im2gps3k_people")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    data = Path(args.data)
    rows = load_rows(data)
    out = data / "evidence_grey"
    out.mkdir(exist_ok=True)
    starts = [s for s in range(0, len(rows), args.batch) if not (out / f"{s:05d}.npz").exists()]
    if starts:
        from geolocate.same_place import SamePlaceLocator

        loc = SamePlaceLocator(method="auto", fill="grey", batch_size=args.batch)
        t0 = time.time()
        for k, s in enumerate(starts, 1):
            ids = [r["id"] for r in rows[s : s + args.batch]]
            evs = loc.evidence([Image.open(data / "masked" / f"{i}.jpg").convert("RGB") for i in ids])
            tmp = out / f"{s:05d}.tmp.npz"
            np.savez(tmp, ids=np.array(ids), kind=np.array([e.method for e in evs]), n=np.array([len(e.weight) for e in evs]),
                     latlon=np.concatenate([e.latlon for e in evs]), weight=np.concatenate([e.weight for e in evs]))
            tmp.replace(out / f"{s:05d}.npz")
            per = (time.time() - t0) / k
            print(f"batch {k}/{len(starts)}  {per / args.batch:.1f} s/photo, ~{per * (len(starts) - k) / 60:.0f} min left", flush=True)
        del loc
    if not (data / "megaloc_grey.npz").exists():
        from geolocate.megaloc import MegaLocEmbedder

        ids = [rows[i]["id"] for g in people_groups(rows) for i in g]
        emb, vecs = MegaLocEmbedder(), []
        for s in range(0, len(ids), args.batch):
            vecs.append(np.asarray(emb.embed([Image.open(data / "masked" / f"{i}.jpg").convert("RGB") for i in ids[s : s + args.batch]])))
        np.savez(data / "megaloc_grey.npz", ids=np.array(ids), vecs=np.concatenate(vecs))
        print(f"MegaLoc: {len(ids)} photos", flush=True)


if __name__ == "__main__":
    main()
