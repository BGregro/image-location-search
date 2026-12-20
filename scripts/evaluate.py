"""Score the geolocator on labelled photos, GeoGuessr-style.

Reports median distance error, accuracy at street/city/region/country/continent
distance thresholds, country hit rate, and the average GeoGuessr score.

    python scripts/evaluate.py --data data/osv5m_sample --out results/baseline
    python scripts/evaluate.py --method streetclip --out results/country_rerank/streetclip
    python scripts/evaluate.py --method retrieval --out results/retrieval
    python scripts/evaluate.py --data data/im2gps --name "Im2GPS (everyday photos)" --method retrieval --out results/im2gps/retrieval
    python scripts/evaluate.py --method zoom --limit 200 --out results/zoom/end_to_end   # needs MAPILLARY_TOKEN
    python scripts/evaluate.py --method mp16 --data data/im2gps --batch-size 256 --out results/mp16/end_to_end

EXIF is ignored here: OSV-5M photos have none, and we want to measure the model.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from geolocate.geo import THRESHOLDS_KM, geoguessr_score, haversine_km
from geolocate.model import GeoCLIPLocator
from geolocate.rerank import CountryRerankedLocator
from geolocate.retrieval import RetrievalLocator
from geolocate.router import AutoLocator

METHODS = {
    "auto": "Auto: street-photo lookup or GeoCLIP + StreetCLIP, chosen per photo",
    "clues": "Auto + clue reading (local Qwen3.5 VLM country prior)",
    "zoom": "Auto + zoom in (nearby Mapillary street photos rerank the top guesses)",
    "mp16": "Auto + MP16 lookup (4.1M Flickr photos, G3's index)",
    "retrieval": "Chipoint v2 similar-photo lookup (SigLIP2 so400m + giant)",
    "geoclip": "GeoCLIP baseline",
    "clip": "GeoCLIP + CLIP country reranking",
    "streetclip": "GeoCLIP + StreetCLIP country reranking",
}


def summarize(df: pd.DataFrame) -> dict:
    d = df["error_km"]
    s = {
        "images": len(df),
        "median_km": round(float(d.median()), 1),
        "mean_km": round(float(d.mean()), 1),
        "geoguessr_avg_score": round(float(df["geoguessr"].mean())),
        "accuracy": {k: round(float((d <= v).mean()), 3) for k, v in THRESHOLDS_KM.items()},
        "country_match": round(float((df["pred_country"] == df["country"]).mean()), 3),
        "top5_best_median_km": round(float(df["top5_best_km"].median()), 1),
    }
    return s


def to_markdown(s: dict, title: str) -> str:
    lines = [f"## {title}", "", f"Images: **{s['images']}**", ""]
    lines += ["| Metric | Value |", "|---|---|"]
    lines.append(f"| Median error | {s['median_km']:,} km |")
    lines.append(f"| Mean error | {s['mean_km']:,} km |")
    lines.append(f"| Avg GeoGuessr score (max 5000) | {s['geoguessr_avg_score']:,} |")
    lines.append(f"| Correct country | {s['country_match']:.1%} |")
    for k, v in s["accuracy"].items():
        lines.append(f"| Within {k} | {v:.1%} |")
    lines.append(f"| Median error of best of top-5 guesses | {s['top5_best_median_km']:,} km |")
    if "seconds_per_image" in s:
        lines.append(f"| Speed (CPU) | {s['seconds_per_image']} s/image |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/osv5m_sample")
    ap.add_argument("--name", default="OSV-5M test sample", help="dataset name for the report title")
    ap.add_argument("--out", default="results/baseline")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--method", choices=METHODS, default="geoclip", help="geoclip = baseline")
    args = ap.parse_args()

    import reverse_geocoder as rg

    data = Path(args.data)
    labels = pd.read_csv(data / "labels.csv", dtype={"id": str})
    if args.limit:
        labels = labels.head(args.limit)

    if args.method == "auto":
        locator = AutoLocator()
    elif args.method == "clues":
        locator = AutoLocator(clues=True)
    elif args.method == "zoom":
        from geolocate.zoom import ZoomLocator

        locator = ZoomLocator()
    elif args.method == "mp16":
        from geolocate.mp16 import MP16Locator

        locator = MP16Locator()  # reads the 38 GB index once per batch: use a large --batch-size
    elif args.method == "retrieval":
        locator = RetrievalLocator()
    elif args.method == "geoclip":
        locator = GeoCLIPLocator()
    else:
        locator = CountryRerankedLocator(args.method)
    rows = []
    t0 = time.time()
    for start in tqdm(range(0, len(labels), args.batch_size), desc="predicting"):
        batch = labels.iloc[start : start + args.batch_size]
        images = [Image.open(data / "images" / f"{i}.jpg") for i in batch["id"]]
        if args.method == "zoom":
            # OSV-5M photos are Mapillary photos (numeric ids): never let the zoom
            # step use the test photo itself or its capture sequence.
            preds = locator.predict(images, top_k=5, exclude_ids=[i if i.isdigit() else None for i in batch["id"]])
        else:
            preds = locator.predict(images, top_k=5)
        for im in images:
            im.close()
        for (_, row), guesses in zip(batch.iterrows(), preds):
            dists = [haversine_km(row.latitude, row.longitude, g.lat, g.lon) for g in guesses]
            rows.append(
                {
                    "id": row["id"],
                    "lat": row.latitude,
                    "lon": row.longitude,
                    "country": row.country,
                    "pred_lat": guesses[0].lat,
                    "pred_lon": guesses[0].lon,
                    "confidence": guesses[0].prob,
                    "error_km": dists[0],
                    "top5_best_km": min(dists),
                    "geoguessr": geoguessr_score(dists[0]),
                    "method": guesses[0].method or args.method,
                }
            )
    elapsed = time.time() - t0

    df = pd.DataFrame(rows)
    hits = rg.search(list(zip(df.pred_lat, df.pred_lon)), mode=1, verbose=False)
    df["pred_country"] = [h["cc"] for h in hits]

    s = summarize(df)
    s["seconds_per_image"] = round(elapsed / len(df), 2)

    # Does the model "know when it knows"? Split by confidence into halves.
    hi = df[df.confidence >= df.confidence.median()]
    lo = df[df.confidence < df.confidence.median()]
    s["by_confidence"] = {
        "high_half_median_km": round(float(hi.error_km.median()), 1),
        "low_half_median_km": round(float(lo.error_km.median()), 1),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "predictions.csv", index=False)
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    md = to_markdown(s, f"{METHODS[args.method]} on {args.name}")
    md += (
        f"\nMore confident half: median {s['by_confidence']['high_half_median_km']:,} km. "
        f"Less confident half: median {s['by_confidence']['low_half_median_km']:,} km.\n"
    )
    (out / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
