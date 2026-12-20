"""Score auto and its parts on an everyday-photo set, from cached candidates.

    python scripts/cache_candidates.py --data data/im2gps3k     # ~2.5-5 h on CPU, resumable
    python scripts/eval_everyday.py --data data/im2gps3k data/im2gps --out results/im2gps3k

Everything comes from <data>/auto_candidates.npz (no models are run):
- auto: the router picks the street lookup or GeoCLIP + StreetCLIP per photo
- streetclip: GeoCLIP + StreetCLIP country reranking for every photo
- geoclip: GeoCLIP's top point
- retrieval: the street-photo lookup (Chipoint v2 gallery) for every photo

Reported for all photos and, where labels.csv has `prob_indoor` (Im2GPS3k),
for the outdoor subset (prob_indoor < 0.5). The 95% bootstrap range of auto's
GeoGuessr average shows how much noise a set of that size carries.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from geolocate.geo import geoguessr_score, haversine_km
from geolocate.rerank import DEFAULT_WEIGHTS, rerank
from geolocate.retrieval import vote

OUTDOOR = 0.5
THRESHOLDS = (1, 25, 200, 750, 2500)


def method_guesses(cand: dict, n: int, method: str, k: int = 5) -> tuple[str, np.ndarray, np.ndarray]:
    """(kind, (k, 2) positions, probs) of one method for cached photo n. kind is the router's call."""
    street = cand["street_p"][n] >= float(cand["threshold"])
    kind = "street" if street else "everyday"
    if method == "retrieval" or (method == "auto" and street):
        latlon, sims = cand["nn_latlon"][n], cand["nn_sims"][n]
        picks = vote(latlon, sims, k)
        return kind, np.array([latlon[i] for i, _ in picks]), np.array([p for _, p in picks])
    if method == "geoclip":
        return kind, cand["gallery"][cand["top_idx"][n][:k]], cand["top_p"][n][:k]
    idx, p = rerank(cand["top_idx"][n], cand["top_p"][n], cand["country_p"][n], cand["cc_idx"], DEFAULT_WEIGHTS["streetclip"])
    return kind, cand["gallery"][idx[:k]], p[:k]


def load(data: Path):
    """(labels indexed like the cache, cache dict)."""
    cand = dict(np.load(data / "auto_candidates.npz", allow_pickle=False))
    labels = pd.read_csv(data / "labels.csv", dtype={"id": str}).set_index("id").loc[[str(i) for i in cand["ids"]]]
    return labels.reset_index(), cand


def summarize(err_km: np.ndarray, pred_cc=None, true_cc=None) -> dict:
    e = np.asarray(err_km, dtype=np.float64)
    s = {"images": int(len(e)), "geoguessr_avg_score": round(float(np.mean([geoguessr_score(x) for x in e]))),
         "median_km": round(float(np.median(e)), 1)}
    if pred_cc is not None:
        s["country_match"] = round(float((np.asarray(pred_cc) == np.asarray(true_cc)).mean()), 3)
    for t in THRESHOLDS:
        s[f"within_{t}km"] = round(float((e <= t).mean()), 3)
    return s


def bootstrap_range(values: np.ndarray, seed: int = 1, n: int = 2000) -> list[float]:
    m = np.random.default_rng(seed).choice(values, (n, len(values))).mean(1)
    return [round(float(np.percentile(m, 2.5)), 1), round(float(np.percentile(m, 97.5)), 1)]


def header() -> list[str]:
    cols = ["GeoGuessr avg", "Median km", "Country"] + [f"≤{t:,} km" for t in THRESHOLDS]
    return ["| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]


def row_md(name: str, s: dict) -> str:
    c = s.get("country_match", float("nan"))
    cells = [f"{s['geoguessr_avg_score']:,}", f"{s['median_km']:,}", "–" if c != c else f"{c:.1%}"]
    cells += [f"{s[f'within_{t}km']:.1%}" for t in THRESHOLDS]
    return f"| {name} | " + " | ".join(cells) + " |"


def main() -> None:
    import reverse_geocoder as rg

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/im2gps3k", "data/im2gps"])
    ap.add_argument("--out", default="results/im2gps3k")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    report, md = {}, ["# Everyday photos: auto and its parts", ""]
    for d in map(Path, args.data):
        labels, cand = load(d)
        truth = labels[["latitude", "longitude"]].to_numpy(float)
        preds, kinds = {}, None
        for m in ("auto", "streetclip", "geoclip", "retrieval"):
            got = [method_guesses(cand, n, m) for n in range(len(labels))]
            kinds = np.array([g[0] for g in got])
            preds[m] = np.array([g[1][0] for g in got])
        subsets = {"all": np.ones(len(labels), bool)}
        if "prob_indoor" in labels:
            subsets[f"outdoor (prob_indoor < {OUTDOOR})"] = labels.prob_indoor.to_numpy() < OUTDOOR
        rep = {"street_share": round(float((kinds == "street").mean()), 3)}
        per_photo = pd.DataFrame({"id": labels.id, "kind": kinds})
        for m, p in preds.items():
            per_photo[f"{m}_km"] = [haversine_km(a, b, c, e) for (a, b), (c, e) in zip(truth, p)]
            per_photo[f"{m}_cc"] = [h["cc"] for h in rg.search([tuple(x) for x in p], mode=1, verbose=False)]
        for name, mask in subsets.items():
            sub = per_photo[mask]
            rep[name] = {m: summarize(sub[f"{m}_km"], sub[f"{m}_cc"], labels.country[mask]) for m in preds}
            rep[name]["auto_geoguessr_95ci"] = bootstrap_range(np.array([geoguessr_score(x) for x in sub.auto_km]))
            md += [f"## {d.name}: {name}, {int(mask.sum())} photos ({rep['street_share']:.0%} of all routed as street photos)", ""]
            md += header()
            md += [row_md(lbl, rep[name][m]) for m, lbl in [("auto", "**auto (default)**"), ("streetclip", "GeoCLIP + StreetCLIP"),
                                                            ("geoclip", "GeoCLIP"), ("retrieval", "street-photo lookup")]]
            lo, hi = rep[name]["auto_geoguessr_95ci"]
            md += ["", f"auto's GeoGuessr average, 95% bootstrap range: {lo:,} to {hi:,} (±{(hi - lo) / 2:.0f}).", ""]
        report[d.name] = rep
        per_photo.to_csv(out / f"{d.name}_predictions.csv", index=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
