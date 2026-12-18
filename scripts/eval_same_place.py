"""Does combining several photos of one place beat using one photo?

Uses places from scripts/prepare_osv5m_places.py (5 OSV-5M photos each, all
within 5 km) and the `auto` method's saved per-photo candidates from
scripts/cache_candidates.py, so every setting is tried in seconds:

    python scripts/prepare_osv5m_places.py
    python scripts/cache_candidates.py --data data/osv5m_places   # ~95 min on 4 CPUs
    python scripts/eval_same_place.py --out results/same_place

The answer is always photo 1's true position; photos 2..k are added as help.
Ways to combine k photos that are compared:
- one photo:      photo 1 alone (the normal `auto` method)
- most confident: the single guess, among the k photos' own guesses, with the highest confidence
- pool:           add the photos' candidate clouds together (sum)
- combine:        multiply them, with a floor for photos that don't fit (same_place.py)

Settings for pool and combine are chosen on the "tune" places, then reported on
the "test" places. A stress test swaps photo k for a photo of another place,
to see how much one wrong photo hurts. Tuning counts both the normal and the
stress test, so the settings don't trade away safety for a few points.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import reverse_geocoder as rg

from geolocate.geo import geoguessr_score
from geolocate.rerank import RerankWeights, rerank
from geolocate.retrieval import VoteSettings, vote
from geolocate.same_place import (
    DEFAULT_SETTINGS,
    Evidence,
    FuseSettings,
    cross_km,
    everyday_evidence,
    pick,
    street_evidence,
    support,
)

STREETCLIP = RerankWeights(country_weight=3.0, country_mass_weight=2.0, top_n=1000)  # rerank.DEFAULT_WEIGHTS
KS = (1, 2, 3, 5)
GRID = {
    "radius_km": (10.0, 25.0, 50.0),
    "broad_km": (250.0, 1000.0),
    "broad_weight": (0.0, 0.03, 0.1, 0.3, 1.0),
    "floor": (0.001, 0.01, 0.03, 0.1),
}


def load(data: Path):
    """Per-photo evidence and own single-photo guess (lat, lon, confidence), as `auto` makes them."""
    labels = pd.read_csv(data / "labels.csv", dtype={"id": str})
    c = np.load(data / "auto_candidates.npz")
    assert list(c["ids"]) == list(labels.id), "candidates don't match labels.csv"
    evidence, own = [], []
    for n in range(len(labels)):
        if c["street_p"][n] >= c["threshold"]:
            ll, sims = c["nn_latlon"][n], c["nn_sims"][n]
            evidence.append(street_evidence(ll, sims))
            i, share = vote(ll, sims, 1, VoteSettings())[0]
            own.append((ll[i, 0], ll[i, 1], share))
        else:
            idx, p = rerank(c["top_idx"][n], c["top_p"][n], c["country_p"][n], c["cc_idx"], STREETCLIP)
            evidence.append(everyday_evidence(c["gallery"][idx], p))
            own.append((*c["gallery"][idx[0]], p[0]))
    return labels, evidence, np.array(own)


def groups(labels: pd.DataFrame, split: str, stranger: int = 0):
    """Photo rows per place, in order. stranger=k: photo k comes from the next place instead."""
    places = [g.sort_values("photo").index.to_numpy() for _, g in labels[labels.split == split].groupby("place")]
    out = []
    for j, rows in enumerate(places):
        rows = rows.copy()
        if stranger:
            rows[stranger - 1] = places[(j + 1) % len(places)][0]
        out.append(rows)
    return out


class Place:
    """Distances computed once per place, reused for every setting and k."""

    def __init__(self, rows, evidence: list[Evidence]):
        self.ev = [evidence[r] for r in rows]
        self.sizes = np.cumsum([0] + [len(e.weight) for e in self.ev])
        self.points = np.concatenate([e.latlon for e in self.ev])
        self.d = [cross_km(self.points, e.latlon) for e in self.ev]

    def guess(self, k: int, s: FuseSettings, how: str):
        m = self.sizes[k]
        sup = np.stack([support(e, d[:m], s) for e, d in zip(self.ev[:k], self.d[:k])])
        score = np.log(s.floor + sup).sum(0) if how == "combine" else np.log(sup.sum(0) + 1e-300)
        i = pick(self.points[:m], score, s.radius_km, 1, shortlist=300)[0][0]
        return self.points[i]


def run(places, truth, own, rows_list, k, how, s=DEFAULT_SETTINGS):
    """Guesses (n, 2) for one way of combining."""
    out = []
    for p, rows in zip(places, rows_list):
        if how == "one photo":
            out.append(own[rows[0], :2])
        elif how == "most confident":
            out.append(own[rows[:k][np.argmax(own[rows[:k], 2])], :2])
        else:
            out.append(p.guess(k, s, how))
    return np.array(out)


def errors(guess, truth):
    return np.array([cross_km(g[None], t[None])[0, 0] for g, t in zip(guess, truth)])


def metrics(guess, truth, country) -> dict:
    e = errors(guess, truth)
    cc = [h["cc"] for h in rg.search([tuple(map(float, g)) for g in guess], mode=1, verbose=False)]
    return {
        "median_km": round(float(np.median(e)), 1),
        "geoguessr": round(float(np.mean([geoguessr_score(x) for x in e]))),
        "within_1km": round(float((e <= 1).mean()), 3),
        "within_25km": round(float((e <= 25).mean()), 3),
        "within_200km": round(float((e <= 200).mean()), 3),
        "country": round(float(np.mean(np.array(cc) == country)), 3),
    }


def bootstrap(a, b, n=2000, seed=0):
    """95% interval of mean(a - b) over places."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return [round(float(np.percentile(m, 2.5))), round(float(np.percentile(m, 97.5)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/osv5m_places")
    ap.add_argument("--out", default="results/same_place")
    args = ap.parse_args()

    labels, evidence, own = load(Path(args.data))
    lat_lon = labels[["latitude", "longitude"]].to_numpy()

    def setup(split, stranger=0):
        rl = groups(labels, split, stranger)
        truth = np.array([lat_lon[r[0]] for r in rl])
        country = labels.country.to_numpy()[[r[0] for r in rl]]
        return rl, [Place(r, evidence) for r in rl], truth, country

    # 1. Tune on the tune places: mean GeoGuessr score over k = 2, 3, 5, plus
    #    k = 3, 5 with one stranger photo (real photo sets may contain one).
    tune_sets = [(*setup("tune")[:3], KS[1:])] + [(*setup("tune", stranger=k)[:3], [k]) for k in KS[2:]]
    best, tuning = {}, []
    for how in ("pool", "combine"):
        for vals in itertools.product(*GRID.values()):
            s = FuseSettings(**dict(zip(GRID, vals)))
            if how == "pool" and s.floor != GRID["floor"][0]:
                continue  # floor has no effect on pool
            sc = np.mean(
                [
                    np.mean([geoguessr_score(x) for x in errors(run(places, truth, own, rl, k, how, s), truth)])
                    for rl, places, truth, ks in tune_sets
                    for k in ks
                ]
            )
            tuning.append({"how": how, **s.__dict__, "geoguessr": round(float(sc), 1)})
            if sc > best.get(how, (-1, None))[0]:
                best[how] = (sc, s)
        print(f"best {how} on tune: {best[how]}")

    # 2. Report on test places, plus the one-stranger stress test.
    report = {"settings": {h: b[1].__dict__ for h, b in best.items()}, "test": {}, "stranger": {}}
    scores = {}
    for name in ("test", "stranger"):
        for k in KS:
            if name == "stranger" and k < 3:
                continue  # with 1 or 2 photos there is no majority to outvote a stranger
            rl, places, truth, country = setup("test", stranger=k if name == "stranger" else 0)
            for how in ("one photo", "most confident", "pool", "combine"):
                if (k == 1) != (how == "one photo"):
                    continue
                g = run(places, truth, own, rl, k, how, best.get(how, (0, DEFAULT_SETTINGS))[1])
                report[name][f"{how}, {k} photo{'s' * (k > 1)}"] = metrics(g, truth, country)
                scores[name, how, k] = [geoguessr_score(x) for x in errors(g, truth)]
    base = scores["test", "one photo", 1]
    report["gain_vs_one_photo_95ci"] = {
        f"{how}, {k} photos": bootstrap(scores["test", how, k], base)
        for how in ("most confident", "pool", "combine")
        for k in KS[1:]
    }
    report["places"] = {"tune": int((labels.split == "tune").sum() // 5), "test": int((labels.split == "test").sum() // 5)}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame(tuning).sort_values("geoguessr", ascending=False).to_csv(out / "tuning.csv", index=False)
    lines = [
        f"## Several photos of one place ({report['places']['test']} test places, OSV-5M)",
        "",
        "| Photos used | GeoGuessr avg | Median error | Within 1 km | Within 25 km | Within 200 km | Correct country |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, title in (("test", ""), ("stranger", "**One of the photos is from a different place:**")):
        if title:
            lines += [f"| {title} | | | | | | |"]
        for key, m in report[name].items():
            lines.append(
                f"| {key} | {m['geoguessr']:,} | {m['median_km']:,} km | {m['within_1km']:.1%} | "
                f"{m['within_25km']:.1%} | {m['within_200km']:.1%} | {m['country']:.1%} |"
            )
    lines += ["", "Gain in GeoGuessr points over one photo (95% bootstrap interval):", ""]
    lines += [f"- {k}: {v[0]:+} to {v[1]:+}" for k, v in report["gain_vs_one_photo_95ci"].items()]
    lines += ["", f"Settings (tuned on {report['places']['tune']} separate places): `{report['settings']}`"]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
