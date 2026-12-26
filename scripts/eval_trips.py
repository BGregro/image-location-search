"""Do known trips (trips.py) help, and how much harm can wrong ones do?

No labelled collection with travel records exists, so this combines real photos
with *simulated* records: the Im2GPS photos (237) with GeoCLIP's 1000 candidates,
and for each photo a made-up list of 100 visited places (the true spots of other
test photos, moved 0-40 km as an airport would be), with or without the photo's
own place, and with a right, wrong or missing date. It measures the mechanism, not
the accuracy on any real collection.

    python scripts/prepare_im2gps.py
    python scripts/eval_trips.py --data data/im2gps --out results/trips
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from geolocate.geo import geoguessr_score
from geolocate.same_place import Evidence, cross_km, fuse, pick
from geolocate.trips import TripPrior, TripSettings, Visit

PLACES = 100
DAY = date(2005, 6, 15)

# name -> (is the true place in the list?, date: None, "right" or "wrong")
SCENARIOS = {
    "true place listed, no date": (True, None),
    "true place listed, right date": (True, "right"),
    "true place listed, wrong date": (True, "wrong"),
    "true place missing, no date": (False, None),
    "true place missing, wrong date": (False, "wrong"),
}


def candidates(data: Path):
    """GeoCLIP's top 1000 points per photo, cached in <data>/geoclip_top1000.npz."""
    cache = data / "geoclip_top1000.npz"
    with open(data / "labels.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    truth = np.array([[float(r["latitude"]), float(r["longitude"])] for r in rows])
    if not cache.exists():
        from PIL import Image

        from geolocate.model import GeoCLIPLocator

        geo, ll, p = GeoCLIPLocator(), [], []
        for i in range(0, len(rows), 8):
            ims = [Image.open(data / "images" / f"{r['id']}.jpg") for r in rows[i : i + 8]]
            idx, probs, _ = geo.predict_raw(ims)
            ll.append(geo._gallery[idx].cpu().numpy())
            p.append(probs.cpu().numpy())
            print(f"  {min(i + 8, len(rows))}/{len(rows)}", flush=True)
        np.savez(cache, latlon=np.concatenate(ll), p=np.concatenate(p))
    z = np.load(cache)
    return truth, [Evidence(ll.astype(float), p / p.sum(), "geoclip") for ll, p in zip(z["latlon"], z["p"].astype(float))]


def moved(points, rng):
    """Points moved 0-40 km in a random direction: airports are not where the photos are."""
    d, a = rng.uniform(0, 40, len(points)) / 111.2, rng.uniform(0, 2 * np.pi, len(points))
    lat = points[:, 0] + d * np.cos(a)
    return np.stack([lat, points[:, 1] + d * np.sin(a) / np.cos(np.radians(points[:, 0]))], 1)


def visit_list(n, truth, listed, when, rng):
    """Simulated records for photo n. Visits per place are skewed: a few places many times."""
    others = np.flatnonzero(cross_km(truth[[n]], truth)[0] > 100)
    spots = moved(truth[rng.choice(others, PLACES - listed, replace=False)], rng)
    if listed:
        spots = np.concatenate([moved(truth[[n]], rng), spots])
    out = []
    for k, (lat, lon) in enumerate(spots):
        for _ in range(rng.geometric(0.4)):
            d = DAY + timedelta(days=int(rng.integers(30, 3000)))
            out.append(Visit(f"p{k}", lat, lon, d, d + timedelta(days=2)))
    if when:  # who has a stay on the photo's (claimed) day: the true place, or some other one
        k = 0 if when == "right" else int(rng.integers(listed, PLACES))
        out.append(Visit(f"p{k}", *spots[k], DAY, DAY + timedelta(days=2)))
    return out


def score(guesses, truth):
    km = np.array([cross_km(g[None], t[None])[0, 0] for g, t in zip(guesses, truth)])
    return {"geoguessr": float(np.mean([geoguessr_score(x) for x in km])), "km25": float((km <= 25).mean()),
            "km200": float((km <= 200).mean()), "median_km": float(np.median(km))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/im2gps")
    ap.add_argument("--out", default="results/trips")
    ap.add_argument("--repeats", type=int, default=3, help="random visit lists per photo")
    args = ap.parse_args()
    truth, evs = candidates(Path(args.data))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fused = [fuse([e], top_k=1) for e in evs]  # the distances are the slow part: fuse once, reweigh after

    def guess(prior=None, dates=()):
        res = []
        for n, (pts, sc, _, picks) in enumerate(fused):
            if prior is not None:
                picks = pick(pts, sc, 25.0, 1, prior=lambda q, n=n: prior[n](q, dates))
            res.append(pts[picks[0][0]])
        return np.array(res)

    results = {"photos only": score(guess(), truth)}
    strengths = {"default (x2-3, dated x8)": TripSettings(), "weaker (x1.5-2, dated x4)": TripSettings(visited=1.5, often=2, dated=4),
                 "stronger (x4-8, dated x30)": TripSettings(visited=4, often=8, dated=30)}
    for sname, s in strengths.items():
        for name, (listed, when) in SCENARIOS.items():
            runs = []
            for rep in range(args.repeats):
                rng = np.random.default_rng(rep)
                priors = [TripPrior(visit_list(n, truth, listed, when, rng), s) for n in range(len(truth))]
                runs.append(score(guess(priors, [((DAY, DAY), 1.0)] if when else ()), truth))
            results[f"{sname} | {name}"] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
            print(sname, "|", name, results[f"{sname} | {name}"], flush=True)
    (out / "summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    lines = ["| Records | GeoGuessr avg | Median km | <=25 km | <=200 km |", "|---|---|---|---|---|"]
    lines += [f"| {k.replace(' | ', ': ')} | {r['geoguessr']:,.0f} | {r['median_km']:,.0f} | {r['km25']:.1%} | {r['km200']:.1%} |"
              for k, r in results.items()]
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
