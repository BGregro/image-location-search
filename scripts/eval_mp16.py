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
  eval_zoom.py, so no photo helps pick its own setting. A second row uses one
  fixed setting for all sets (everyday weight tuned on im2gps3k, street
  weight on the OSV-5M sample), as a shipped --method mp16 would.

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
from geolocate.mp16 import combine_ranked, mp16_vote

WEIGHTS = [0, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 5]
RADIUS_KM = 25
K = 5


def mp16_guesses(row: dict, k: int = K) -> tuple[np.ndarray, np.ndarray]:
    return mp16_vote(np.array(row["latlon"], float), np.array(row["sims"], float), k)


def combine(auto_ll, auto_p, mp_ll, mp_p, w: float) -> np.ndarray:
    """Best (lat, lon) under score(c) = auto(c) + w * mp16(c), exactly as MP16Locator ranks them."""
    cands, _, order = combine_ranked(auto_ll, auto_p, mp_ll, mp_p, w, RADIUS_KM)
    return cands[order[0]]


def prepare(d: Path):
    labels, cand = load(d)
    nb = {r["id"]: r for r in map(json.loads, (d / "mp16_neighbours.jsonl").read_text().splitlines())}
    if "latlon" not in next(iter(nb.values())):
        raise SystemExit(f"{d}/mp16_neighbours.jsonl has no coordinates: download the MP16-Pro metadata, then run cache_mp16.py search again")
    rows = []
    for n, img_id in enumerate(labels.id):
        kind, a_ll, a_p = method_guesses(cand, n, "auto")
        m_ll, m_p = mp16_guesses(nb[str(img_id)])
        rows.append({"kind": kind, "a_ll": a_ll, "a_p": a_p / max(a_p.sum(), 1e-12), "m_ll": m_ll, "m_p": m_p / max(m_p.sum(), 1e-12)})
    return labels, rows


def predict(rows, ws: dict, idx) -> np.ndarray:
    return np.array([combine(rows[i]["a_ll"], rows[i]["a_p"], rows[i]["m_ll"], rows[i]["m_p"], ws.get(rows[i]["kind"], 0)) for i in idx])


def errors(rows, truth, ws: dict, idx) -> np.ndarray:
    return np.array([haversine_km(*truth[i], *p) for i, p in zip(idx, predict(rows, ws, idx))])


def best_w(rows, truth, idx, kind) -> float:
    idx = [i for i in idx if rows[i]["kind"] == kind]
    if not idx:
        return 0
    scores = [np.mean([geoguessr_score(e) for e in errors(rows, truth, {kind: w}, idx)]) for w in WEIGHTS]
    return WEIGHTS[int(np.argmax(scores))]  # ties keep the smaller weight


def main() -> None:
    import reverse_geocoder as rg

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/im2gps3k", "data/im2gps", "data/osv5m_sample"])
    ap.add_argument("--out", default="results/mp16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tune-everyday", default="im2gps3k", help="data set whose everyday photos fix the shipped everyday weight")
    ap.add_argument("--tune-street", default="osv5m_sample", help="data set whose street photos fix the shipped street weight")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sets = {d.name: prepare(d) for d in map(Path, args.data)}
    truths = {k: lab[["latitude", "longitude"]].to_numpy(float) for k, (lab, _) in sets.items()}
    ship = {}
    for kind, src in (("everyday", args.tune_everyday), ("street", args.tune_street)):
        if src in sets:
            rows = sets[src][1]
            ship[kind] = best_w(rows, truths[src], range(len(rows)), kind)
    report = {"shipped_weights": ship, "shipped_weights_tuned_on": {"everyday": args.tune_everyday, "street": args.tune_street}}
    md = ["# MP16 lookup (4.1M Flickr photos, G3's index): does it help?", "",
          f"Fixed setting (what `--method mp16` would ship): everyday weight {ship.get('everyday')} tuned on all of {args.tune_everyday}, "
          f"street weight {ship.get('street')} tuned on all of {args.tune_street}. On those sets the fixed row is in-sample; elsewhere it is a clean test.", "",
          "Checks (overlap with G3's own neighbours, neighbours near the truth vs chance, leakage) and cost: [checks.md](checks.md).", ""]

    def country(pred):
        return np.array([h["cc"] for h in rg.search([tuple(x) for x in pred], mode=1, verbose=False)])

    for name_d, (labels, rows) in sets.items():
        truth, n = truths[name_d], len(rows)
        kinds = np.array([r["kind"] for r in rows])
        fold = np.random.default_rng(args.seed).permutation(n) % 2
        cv_pred, chosen = np.zeros((n, 2)), []
        for f in (0, 1):
            train, test = np.where(fold != f)[0], np.where(fold == f)[0]
            ws = {k: best_w(rows, truth, train, k) for k in ("street", "everyday")}
            chosen.append(ws)
            cv_pred[test] = predict(rows, ws, test)
        preds = {"auto": predict(rows, {}, range(n)), "mp16": np.array([r["m_ll"][0] for r in rows]),
                 "cv": cv_pred, "fixed": predict(rows, ship, range(n))}
        errs = {k: np.array([haversine_km(*t, *p) for t, p in zip(truth, v)]) for k, v in preds.items()}
        ccs = {k: country(v) for k, v in preds.items()}

        subsets = {"all": np.ones(n, bool)}
        if "prob_indoor" in labels:
            subsets[f"outdoor (prob_indoor < {OUTDOOR})"] = labels.prob_indoor.to_numpy() < OUTDOOR
        rep = {"cv_chosen_weights": chosen}
        sc = {k: np.array([geoguessr_score(e) for e in v]) for k, v in errs.items()}
        in_sample = name_d in (args.tune_everyday, args.tune_street)
        for name, mask in subsets.items():
            S = lambda k: summarize(errs[k][mask], ccs[k][mask], labels.country[mask])
            g_cv, g_fx = (sc["cv"] - sc["auto"])[mask], (sc["fixed"] - sc["auto"])[mask]
            r = rep[name] = {"auto": S("auto"), "mp16": S("mp16"), "auto_plus_mp16_cv": S("cv"), "auto_plus_mp16_fixed": S("fixed"),
                             "geoguessr_gain_cv": round(float(g_cv.mean()), 1), "geoguessr_gain_cv_95ci": bootstrap_range(g_cv),
                             "geoguessr_gain_fixed": round(float(g_fx.mean()), 1), "geoguessr_gain_fixed_95ci": bootstrap_range(g_fx),
                             "street_photos": int((kinds[mask] == "street").sum())}
            md += [f"## {name_d}: {name}, {int(mask.sum())} photos ({r['street_photos']} routed as street photos)", ""] + header()
            md += [row_md("auto (default)", r["auto"]), row_md("mp16 alone", r["mp16"]),
                   row_md("auto + mp16 (2-fold CV)", r["auto_plus_mp16_cv"]),
                   row_md("auto + mp16 (fixed setting" + (", in-sample)" if in_sample else ")"), r["auto_plus_mp16_fixed"]), "",
                   f"GeoGuessr gain per photo, 2-fold CV: {r['geoguessr_gain_cv']:+} (95% bootstrap range {r['geoguessr_gain_cv_95ci'][0]:+} to {r['geoguessr_gain_cv_95ci'][1]:+}); "
                   f"fixed setting: {r['geoguessr_gain_fixed']:+} ({r['geoguessr_gain_fixed_95ci'][0]:+} to {r['geoguessr_gain_fixed_95ci'][1]:+}).", ""]
        md += [f"Weights chosen per fold ({name_d}): {chosen}", ""]
        report[name_d] = rep
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
