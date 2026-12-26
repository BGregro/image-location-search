"""Does the season check (season.py) add anything to undated trip lists?

Dated OSV-5M photos from the test photographers of prepare_season_set.py, with GeoCLIP's
1000 candidates. Each photo gets a *simulated* list of 100 visited places, as in
eval_trips.py. The photo's date is not given to the tool, except in the first scenario (date
known, no trip list). Its true place is in the list
with stays that include the real date, plus 0, 2 or 11 stays on random days; or it is in
the list with wrong stays only; or it isn't in the list at all.

    python scripts/prepare_season_set.py && python scripts/train_season.py
    python scripts/eval_season.py --data data/season --out results/season
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from eval_trips import moved, score
from geolocate.same_place import Evidence, cross_km, fuse, pick
from geolocate.season import SeasonReader
from geolocate.trips import TripPrior, Visit

PLACES = 100
# name -> (is the true place listed, does a stay hold the real date, extra random stays there)
SCENARIOS = {
    "true place listed, only the real stay": (True, True, 0),
    "true place listed, real stay + 2 others": (True, True, 2),
    "true place listed, real stay + 11 others": (True, True, 11),
    "true place listed, real stay missing (3 others)": (True, False, 3),
    "true place not listed": (False, False, 0),
}


def geoclip_candidates(x, top_n: int = 1000):
    import torch
    import torch.nn.functional as F

    from geolocate.model import GeoCLIPLocator

    geo = GeoCLIPLocator()
    with torch.no_grad():
        f = F.normalize(geo.model.image_encoder.mlp(torch.as_tensor(x)), dim=1)
        top = (geo._scale * f @ geo._loc_feats.t()).softmax(-1).topk(top_n, dim=1)
    return geo._gallery[top.indices].numpy().astype(float), top.values.numpy().astype(float)


def one(job, repeats: int):
    """All scenarios for one photo -> {name: [[lat, lon] per repeat]}."""
    n, ll, p, x, day, truth = job
    pts, sc, _, picks = fuse([Evidence(ll, p / p.sum(), "geoclip")], top_k=1)
    season = SeasonReader()(x)
    out = {"photos only": [pts[picks[0][0]]] * repeats}

    def date_and_season(q):  # tried, no gain: with a known photo date, does the season rule out places?
        cells, back = np.unique(np.round(q), axis=0, return_inverse=True)
        return np.log([season.fit(lat, lon, [day]) for lat, lon in cells])[back.reshape(-1)]

    best = pick(pts, sc, 25.0, 1, prior=date_and_season)[0][0]
    out["no trip list, photo date known | no season"] = out["photos only"]
    out["no trip list, photo date known | with season"] = [pts[best]] * repeats
    others = np.flatnonzero(cross_km(truth[[n]], truth)[0] > 100)
    for name, (listed, real, extra) in SCENARIOS.items():
        for rep in range(repeats):
            rng = np.random.default_rng([rep, n])
            spots = moved(truth[rng.choice(others, PLACES - listed, replace=False)], rng)
            visits = []

            def stay(k, spot, start):
                visits.append(Visit(f"p{k}", *spot, start, start + timedelta(days=2)))

            def anyday():
                return date(2000, 1, 1) + timedelta(days=int(rng.integers(0, 3650)))

            for k, spot in enumerate(spots):
                for _ in range(rng.geometric(0.4)):
                    stay(k, spot, anyday())
            if listed:
                here = moved(truth[[n]], rng)[0]
                if real:
                    stay("true", here, day - timedelta(days=1))
                for _ in range(extra):
                    stay("true", here, anyday())
            prior = TripPrior(visits)
            for label, s in (("no season", None), ("with season", season)):
                best = pick(pts, sc, 25.0, 1, prior=lambda q: prior(q, (), s))[0][0]
                out.setdefault(f"{name} | {label}", []).append(pts[best])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/season")
    ap.add_argument("--out", default="results/season")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    d = pd.read_csv(Path(args.data) / "labels.csv", dtype={"id": str})
    te = np.flatnonzero(d.split == "test")
    raw = np.load(Path(args.data) / "features.npz")["x"][te]
    truth = d.loc[te, ["latitude", "longitude"]].to_numpy(float)
    ll, p = geoclip_candidates(raw)
    x = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    jobs = [(n, ll[n], p[n], x[n], date.fromisoformat(d.date[te[n]]), truth) for n in range(len(te))]
    with ProcessPoolExecutor() as ex:
        runs = list(ex.map(partial(one, repeats=args.repeats), jobs, chunksize=8))

    results, rng = {}, np.random.default_rng(0)
    pts = {k: np.array([r[k] for r in runs]) for k in runs[0]}  # (photos, repeats, 2)
    for k, g in pts.items():
        per = [score(g[:, r], truth) for r in range(args.repeats)]
        results[k] = {m: float(np.mean([q[m] for q in per])) for m in per[0]}
    lines = ["| Trip list | Median km | <=25 km | <=200 km | GeoGuessr avg | season's gain (95% range) |", "|---|---|---|---|---|---|"]
    for k, r in results.items():
        gain = ""
        if k.endswith("with season"):
            from geolocate.geo import geoguessr_score, haversine_km

            pt = lambda g: np.array([[geoguessr_score(haversine_km(*g[n, q], *truth[n])) for q in range(args.repeats)]
                                     for n in range(len(truth))]).mean(1)
            diff = pt(pts[k]) - pt(pts[k.replace("with season", "no season")])
            boot = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
            r["gain"], r["gain_95"] = float(diff.mean()), [float(v) for v in np.percentile(boot, [2.5, 97.5])]
            gain = f"{r['gain']:+.0f} ({r['gain_95'][0]:+.0f} to {r['gain_95'][1]:+.0f})"
        lines.append(f"| {k.replace(' | ', ', ')} | {r['median_km']:,.0f} | {r['km25']:.1%} | {r['km200']:.1%} | {r['geoguessr']:,.0f} | {gain} |")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "trips.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
