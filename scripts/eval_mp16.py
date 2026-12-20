"""Does a lookup among 4.1M Flickr photos (MP16) help? auto vs mp16 vs auto + mp16.

Needs <data>/auto_candidates.npz (scripts/cache_candidates.py) and
<data>/mp16_neighbours.jsonl with coordinates (scripts/cache_mp16.py search,
after the MP16-Pro metadata is downloaded).

    python scripts/eval_mp16.py --data data/im2gps3k data/im2gps data/osv5m_sample --out results/mp16

Methods:
- mp16 alone: similarity-weighted vote over the 50 neighbours' coordinates,
  the same vote retrieval.py uses for street neighbours.
- auto + mp16: candidates are auto's top 5 and mp16's top 5 vote clusters.
      score(c) = auto(c) + w * mp16(c)
  auto(c) = the highest auto probability among auto's guesses within 25 km of
  c, mp16(c) = the share of mp16 votes within 25 km. With w = 0 this is
  exactly auto. w is chosen separately for street and everyday photos (the
  router's call) by 2-fold cross-validation, as in eval_clues.py and
  eval_zoom.py, so no photo helps pick its own setting.

Reported for all photos and, on Im2GPS3k, the outdoor subset, with a 95%
bootstrap range for the GeoGuessr gain per photo.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from eval_everyday import OUTDOOR, bootstrap_range, header, load, method_guesses, row_md, summarize
from geolocate.geo import geoguessr_score, haversine_km
from geolocate.retrieval import vote
from geolocate.same_place import cross_km

WEIGHTS = [0, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 5]
RADIUS_KM = 25
K = 5


def mp16_guesses(row: dict, k: int = K) -> tuple[np.ndarray, np.ndarray]:
    latlon, sims = np.array(row["latlon"], float), np.array(row["sims"], float)
    picks = vote(latlon, sims, k)
    return np.array([latlon[i] for i, _ in picks]), np.array([p for _, p in picks])


def combine(auto_ll, auto_p, mp_ll, mp_p, w: float) -> np.ndarray:
    """Best (lat, lon) under score(c) = auto(c) + w * mp16(c) (see the module docstring)."""
    cands = np.concatenate([auto_ll, mp_ll])
    d_auto, d_mp = cross_km(cands, auto_ll), cross_km(cands, mp_ll)
    a = np.where(d_auto <= RADIUS_KM, auto_p[None, :], 0).max(1)
    m = np.where(d_mp <= RADIUS_KM, mp_p[None, :], 0).sum(1)
    return cands[int(np.argmax(a + w * m))]  # argmax keeps the first on ties: auto's own guesses come first


def main() -> None:
    import reverse_geocoder as rg

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/im2gps3k", "data/im2gps", "data/osv5m_sample"])
    ap.add_argument("--out", default="results/mp16")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    report, md = {}, ["# MP16 lookup (4.1M Flickr photos, G3's index): does it help?", ""]
    for d in map(Path, args.data):
        labels, cand = load(d)
        nb = {r["id"]: r for r in map(json.loads, (d / "mp16_neighbours.jsonl").read_text().splitlines())}
        if "latlon" not in next(iter(nb.values())):
            raise SystemExit(f"{d}/mp16_neighbours.jsonl has no coordinates: download the MP16-Pro metadata, then run cache_mp16.py search again")
        truth = labels[["latitude", "longitude"]].to_numpy(float)
        rows = []
        for n, img_id in enumerate(labels.id):
            kind, a_ll, a_p = method_guesses(cand, n, "auto")
            m_ll, m_p = mp16_guesses(nb[img_id])
            rows.append({"kind": kind, "a_ll": a_ll, "a_p": a_p / max(a_p.sum(), 1e-12), "m_ll": m_ll, "m_p": m_p / max(m_p.sum(), 1e-12)})
        kinds = np.array([r["kind"] for r in rows])

        def errors(ws: dict, idx) -> np.ndarray:
            return np.array([haversine_km(*truth[i], *combine(rows[i]["a_ll"], rows[i]["a_p"], rows[i]["m_ll"], rows[i]["m_p"], ws[rows[i]["kind"]]))
                             for i in idx])

        def best_w(idx, kind):
            idx = [i for i in idx if kinds[i] == kind]
            if not idx:
                return 0
            scores = [np.mean([geoguessr_score(e) for e in errors({kind: w}, idx)]) for w in WEIGHTS]
            return WEIGHTS[int(np.argmax(scores))]  # ties keep the smaller weight

        fold = np.random.default_rng(args.seed).permutation(len(rows)) % 2
        cv_err, chosen = np.zeros(len(rows)), []
        for f in (0, 1):
            train, test = np.where(fold != f)[0], np.where(fold == f)[0]
            ws = {k: best_w(train, k) for k in ("street", "everyday")}
            chosen.append(ws)
            cv_err[test] = errors(ws, test)
        auto_err = errors({"street": 0, "everyday": 0}, range(len(rows)))
        mp_pred = np.array([r["m_ll"][0] for r in rows])
        mp_err = np.array([haversine_km(*t, *p) for t, p in zip(truth, mp_pred)])

        subsets = {"all": np.ones(len(rows), bool)}
        if "prob_indoor" in labels:
            subsets[f"outdoor (prob_indoor < {OUTDOOR})"] = labels.prob_indoor.to_numpy() < OUTDOOR
        rep = {"cv_chosen_weights": chosen}
        cc = {name: [h["cc"] for h in rg.search([tuple(x) for x in p], mode=1, verbose=False)] for name, p in
              [("mp16", mp_pred)]}
        for name, mask in subsets.items():
            gain = np.array([geoguessr_score(e) for e in cv_err[mask]]) - np.array([geoguessr_score(e) for e in auto_err[mask]])
            rep[name] = {"auto": summarize(auto_err[mask]), "mp16": summarize(mp_err[mask], np.array(cc["mp16"])[mask], labels.country[mask]),
                         "auto_plus_mp16_cv": summarize(cv_err[mask]), "geoguessr_gain": round(float(gain.mean()), 1),
                         "geoguessr_gain_95ci": bootstrap_range(gain), "street_photos": int((kinds[mask] == "street").sum())}
            r = rep[name]
            md += [f"## {d.name}: {name}, {int(mask.sum())} photos ({r['street_photos']} routed as street photos)", ""] + header()
            md += [row_md("auto (default)", {**r["auto"], "country_match": float("nan")}), row_md("mp16 alone", r["mp16"]),
                   row_md("auto + mp16 (2-fold CV)", {**r["auto_plus_mp16_cv"], "country_match": float("nan")}), "",
                   f"GeoGuessr gain per photo: {r['geoguessr_gain']:+} (95% bootstrap range {r['geoguessr_gain_95ci'][0]:+} to {r['geoguessr_gain_95ci'][1]:+}).",
                   ""]
        md += [f"Weights chosen per fold ({d.name}): {chosen}", ""]
        report[d.name] = rep
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
