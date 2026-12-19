"""Fetch and embed the Mapillary neighbourhood of each of `auto`'s top guesses, once.

The zoom-in step (src/geolocate/zoom.py) only reorders, or moves, guesses that
`auto` already made. Saving each guess's nearby Mapillary photos and their
similarity to the test photo lets scripts/eval_zoom.py try any weight and snap
threshold in seconds.

Needs the cached auto candidates (scripts/cache_candidates.py) and a
MAPILLARY_TOKEN. Resumable: photos already in the output are skipped.

    python scripts/cache_candidates.py --data data/osv5m_sample
    python scripts/cache_zoom.py --data data/osv5m_sample --limit 200
    python scripts/cache_zoom.py --data data/im2gps --limit 200

Writes <data>/zoom_candidates.jsonl, one line per photo:
    {"id", "kind": "street"|"everyday", "seconds",
     "guesses": [{"lat", "lon", "prob", "local": [[lat, lon, similarity], ...]}, ...]}

Leakage guard: OSV-5M photos come from Mapillary, so for photos with a numeric
(Mapillary) id the photo itself and its whole capture sequence are excluded.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from geolocate.rerank import DEFAULT_WEIGHTS, rerank
from geolocate.retrieval import RetrievalLocator, vote
from geolocate.zoom import ZoomSettings, Zoomer


def auto_guesses(cand: dict, n: int, k: int) -> tuple[str, np.ndarray, np.ndarray]:
    """auto's top-k (kind, (k, 2) positions, probs) for cached photo row n, with no clue prior."""
    if cand["street_p"][n] >= float(cand["threshold"]):
        latlon, sims = cand["nn_latlon"][n], cand["nn_sims"][n]
        picks = vote(latlon, sims, k)
        return "street", np.array([latlon[i] for i, _ in picks]), np.array([p for _, p in picks])
    idx, p = rerank(cand["top_idx"][n], cand["top_p"][n], cand["country_p"][n], cand["cc_idx"], DEFAULT_WEIGHTS["streetclip"])
    return "everyday", cand["gallery"][idx[:k]], p[:k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/osv5m_sample")
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()

    data = Path(args.data)
    out = data / "zoom_candidates.jsonl"
    cand = dict(np.load(data / "auto_candidates.npz", allow_pickle=False))
    ids = [str(i) for i in cand["ids"]][: args.limit]
    done = {json.loads(x)["id"] for x in out.read_text().splitlines() if x.strip()} if out.exists() else set()
    todo = [(n, i) for n, i in enumerate(ids) if i not in done]
    print(f"{len(done)} photos already cached, {len(todo)} to go")
    if not todo:
        return

    settings = ZoomSettings()
    retrieval = RetrievalLocator(towers=settings.towers)
    zoomer = Zoomer(retrieval, settings)
    labels = pd.read_csv(data / "labels.csv", dtype={"id": str}).set_index("id")
    assert set(ids) <= set(labels.index)

    failed = []
    with out.open("a") as f:
        for n, img_id in tqdm(todo, desc=f"zoom on {data.name}"):
            try:
                row = zoom_one(data, cand, n, img_id, retrieval, zoomer, settings)
            except (OSError, ValueError) as e:  # network trouble: skip it, a re-run retries it
                print(f"\nskipped {img_id}: {type(e).__name__}: {e}")
                failed.append(img_id)
                continue
            f.write(json.dumps(row) + "\n")
            f.flush()
    if failed:
        print(f"{len(failed)} photos skipped after network errors; run again to retry them")
        raise SystemExit(2)
    print(f"Saved {out}")


def zoom_one(data, cand, n, img_id, retrieval, zoomer, settings) -> dict:
    """One photo's line of zoom_candidates.jsonl."""
    t0 = time.time()
    with Image.open(data / "images" / f"{img_id}.jpg") as im:
        queries = retrieval.embed([im], towers=settings.towers)
    qv = zoomer.query_vectors(queries, 0)
    kind, latlon, probs = auto_guesses(cand, n, settings.guesses)
    ex_ids, ex_seq = zoomer.exclusions(img_id if img_id.isdigit() else None)
    zoomer.prefetch([(float(a), float(b)) for a, b in latlon], ex_ids, ex_seq)
    guesses = []
    for (lat, lon), p in zip(latlon, probs):
        ll, sims = zoomer.neighbourhood(qv, float(lat), float(lon), ex_ids, ex_seq)
        local = [[round(float(a), 6), round(float(b), 6), round(float(s), 5)] for (a, b), s in zip(ll, sims)]
        guesses.append({"lat": float(lat), "lon": float(lon), "prob": float(p), "local": local})
    return {"id": img_id, "kind": kind, "seconds": round(time.time() - t0, 1), "guesses": guesses}


if __name__ == "__main__":
    main()
