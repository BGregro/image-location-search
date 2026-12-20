"""Run the default `auto` method once per photo and save its raw candidates.

Clue reranking (src/geolocate/clues.py) only reorders candidates that the
`auto` method already produced. Saving those candidates once lets
scripts/eval_clues.py try any clue weight in seconds instead of re-running
the 25 GB of models for every setting.

    python scripts/cache_candidates.py --data data/osv5m_sample
    python scripts/cache_candidates.py --data data/im2gps

Saves <data>/auto_candidates.npz with, for every photo:
- street_p: the router's probability that it is a street-level photo
- nn_idx, nn_sims: the street-photo lookup's 64 nearest gallery photos
- top_idx, top_p, country_p: GeoCLIP's top-1000 points and StreetCLIP's country probabilities
Both methods are saved for every photo, whichever the router picks.

Resumable: each batch is saved to <data>/auto_candidates_parts/ as soon as it
is done, and a re-run skips batches already there (keep the same
--batch-size). The parts are merged into the .npz at the end.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from geolocate.router import AutoLocator, street_probability


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/osv5m_sample")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    data = Path(args.data)
    out = data / "auto_candidates.npz"
    labels = pd.read_csv(data / "labels.csv", dtype={"id": str})
    if args.limit:
        labels = labels.head(args.limit)

    auto = AutoLocator()
    keys = ("street_p", "nn_idx", "nn_sims", "top_idx", "top_p", "country_p")
    part_dir = data / "auto_candidates_parts"
    part_dir.mkdir(exist_ok=True)
    starts = list(range(0, len(labels), args.batch_size))
    todo = [s for s in starts if not (part_dir / f"{s:07d}_{args.batch_size}.npz").exists()]
    print(f"{len(starts) - len(todo)} of {len(starts)} batches already done")
    for s in tqdm(todo, desc=f"auto on {data.name}"):
        ims = [Image.open(data / "images" / f"{i}.jpg") for i in labels.id[s : s + args.batch_size]]
        queries, pooled = auto.street.embed(ims, with_pooled=True)
        idx, sims = auto.street.search(queries)
        ti, tp, cp = auto.everyday.predict_raw(ims)
        batch = dict(street_p=street_probability(pooled.numpy(), auto.w, auto.b), nn_idx=idx, nn_sims=sims, top_idx=ti, top_p=tp, country_p=cp)
        f = part_dir / f"{s:07d}_{args.batch_size}.npz"
        np.savez(f.with_suffix(".tmp.npz"), **{k: np.asarray(v) for k, v in batch.items()})
        f.with_suffix(".tmp.npz").replace(f)  # a batch is either fully saved or not at all
        for im in ims:
            im.close()

    loaded = [np.load(part_dir / f"{s:07d}_{args.batch_size}.npz") for s in starts]
    arrays = {k: np.concatenate([b[k] for b in loaded]) for k in keys}
    np.savez_compressed(
        out,
        ids=labels.id.to_numpy().astype(str),
        **arrays,
        nn_latlon=auto.street.coords[arrays["nn_idx"]],
        codes=np.array(auto.everyday.country.codes),
        cc_idx=auto.everyday.cc_idx,
        gallery=auto.everyday.geo._gallery.cpu().numpy(),
        threshold=auto.threshold,
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
