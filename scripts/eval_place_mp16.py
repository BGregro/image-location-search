"""Several photos of one place, everyday photos: does geolocate-place gain from mp16?

    python scripts/eval_place_mp16.py --neighbours mp16_neighbours_compact512.jsonl

Groups come from im2gps3k: photos by the same photographer (the Flickr owner id
at the end of each photo id) whose true locations are all within 1 km of each
other, 2-5 photos per group (greedy: each unused photo starts a group and takes
the next photos of that photographer that are within 1 km of every member).

Per group, from caches only (auto_candidates.npz, the MP16 neighbour file):
- place, auto: same_place.fuse over each photo's auto evidence (as geolocate-place does)
- place, mp16: everyday photos use the MP16 reranker's candidates instead (street photos keep auto);
  also with half of the weight left on the plain auto cloud (share 0.5)
- single photo, auto / mp16: the first photo alone
The reranker is out of fold: 5 folds split by photographer (as eval_mp16_rerank.py), so
no group is scored by a model that saw any photo of its photographer. Error is the
distance to the first photo's true location.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import eval_mp16_rerank as R
from eval_everyday import bootstrap_range, header, row_md, summarize
from geolocate.geo import geoguessr_score
from geolocate.rerank import DEFAULT_WEIGHTS, rerank
from geolocate.retrieval import VoteSettings
from geolocate.same_place import DEFAULT_SETTINGS, cross_km, everyday_evidence, fuse, mp16_evidence, street_evidence


def make_groups(authors: np.ndarray, truth: np.ndarray, max_km: float = 1.0, size=(2, 5)) -> list[list[int]]:
    groups, used = [], np.zeros(len(authors), bool)
    for a in sorted(set(authors)):
        idx = np.flatnonzero(authors == a)
        for i in idx:
            if used[i]:
                continue
            g = [i]
            for j in idx:
                if len(g) >= size[1]:
                    break
                if j != i and not used[j] and (cross_km(truth[[j]], truth[g])[0] <= max_km).all():
                    g.append(j)
            if len(g) >= size[0]:
                used[g] = True
                groups.append(g)
    return groups


def cluster_range(values: np.ndarray, clusters: np.ndarray, seed: int = 1, n: int = 2000) -> list[float]:
    """95% bootstrap range of the mean, resampling whole clusters (photographers), since groups
    by the same photographer are not independent."""
    rng = np.random.default_rng(seed)
    keys = np.unique(clusters)
    by = [np.flatnonzero(clusters == k) for k in keys]
    sums, counts = np.array([values[b].sum() for b in by]), np.array([len(b) for b in by])
    pick = rng.integers(0, len(keys), (n, len(keys)))
    m = sums[pick].sum(1) / counts[pick].sum(1)
    return [round(float(np.percentile(m, 2.5)), 1), round(float(np.percentile(m, 97.5)), 1)]


def auto_evidence(cand: dict, n: int):
    if cand["street_p"][n] >= float(cand["threshold"]):
        return street_evidence(cand["nn_latlon"][n], cand["nn_sims"][n], VoteSettings())
    idx, p = rerank(cand["top_idx"][n], cand["top_p"][n], cand["country_p"][n], cand["cc_idx"], DEFAULT_WEIGHTS["streetclip"])
    return everyday_evidence(cand["gallery"][idx], p)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/im2gps3k")
    ap.add_argument("--neighbours", default="mp16_neighbours.jsonl")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="results/mp16_fast")
    args = ap.parse_args()
    from sklearn.model_selection import GroupKFold

    R.NEIGHBOURS = args.neighbours
    ds = R.prepare(Path(args.data))
    photos, labels, truth = ds["photos"], ds["labels"], ds["truth"]
    cand = dict(np.load(Path(args.data) / "auto_candidates.npz"))
    authors = labels.id.astype(str).str.rsplit("_", n=1).str[1].to_numpy()

    # out-of-fold reranker scores and picks for every photo
    oof_scores, oof_pick = [None] * len(photos), [0] * len(photos)
    for a, b in GroupKFold(n_splits=args.folds).split(np.zeros(len(photos)), groups=authors):
        lr = R.fit_lr([photos[i] for i in a])
        for i in b:
            if photos[i]["kind"] == "everyday":
                z = lr.score(photos[i]["f"])
                oof_scores[i], oof_pick[i] = 1 / (1 + np.exp(-z)), int(np.argmax(z))

    groups = make_groups(authors, truth)
    sizes = np.bincount([len(g) for g in groups])
    outdoor = labels.prob_indoor.to_numpy() < 0.5
    ev_auto = {i: auto_evidence(cand, photos[i]["n"]) for g in groups for i in g}

    def place(g, share=None):
        evs = []
        for i in g:
            e = ev_auto[i]
            if share is not None and oof_scores[i] is not None:
                e = mp16_evidence(photos[i]["cands"], oof_scores[i], e, share)
            evs.append(e)
        points, _, _, picks = fuse(evs, DEFAULT_SETTINGS, 1)
        return points[picks[0][0]]

    methods = {
        "place, auto (default)": lambda g: place(g),
        "place, mp16": lambda g: place(g, 1.0),
        "place, mp16 (share 0.5)": lambda g: place(g, 0.5),
        "single photo, auto": lambda g: photos[g[0]]["cands"][0],
        "single photo, mp16": lambda g: photos[g[0]]["cands"][oof_pick[g[0]]],
    }
    gt = truth[[g[0] for g in groups]]
    group_author = authors[[g[0] for g in groups]]
    err = {m: cross_km(np.array([f(g) for g in groups]), gt).diagonal() for m, f in methods.items()}
    subsets = {"all groups": np.ones(len(groups), bool),
               "groups of outdoor photos only": np.array([outdoor[g].all() for g in groups])}
    md = ["# geolocate-place with mp16: groups of im2gps3k photos", "",
          f"{len(groups)} groups from {len(set(authors[[i for g in groups for i in g]]))} photographers, "
          f"{sum(len(g) for g in groups)} photos (sizes: " + ", ".join(f"{k} photos: {v}" for k, v in enumerate(sizes) if v) + "). "
          f"Photos in a group: same photographer, true locations within 1 km of each other. Reranker out of fold "
          f"({args.folds} folds by photographer). Neighbours: `{args.neighbours}`.", ""]
    rep = {"groups": len(groups), "sizes": {int(k): int(v) for k, v in enumerate(sizes) if v}}
    sc = {m: np.array([geoguessr_score(e) for e in v]) for m, v in err.items()}
    for name, mask in subsets.items():
        md += [f"## {name} ({int(mask.sum())})", ""] + header()
        r = rep[name] = {}
        for m in methods:
            r[m] = summarize(err[m][mask])
            md.append(row_md(m, r[m]))
        md += ["", "| GeoGuessr gain per group | mean | 95% range, resampling photographers | 95% range, resampling groups |",
               "|---|---|---|---|"]
        for a, b in (("place, mp16", "place, auto (default)"), ("place, mp16 (share 0.5)", "place, auto (default)"),
                     ("place, mp16 (share 0.5)", "single photo, mp16"), ("place, auto (default)", "single photo, auto")):
            g = (sc[a] - sc[b])[mask]
            ci, cg = cluster_range(g, group_author[mask]), bootstrap_range(g)
            r[f"{a} vs {b}"] = {"gain": round(float(g.mean()), 1), "ci95_photographers": ci, "ci95_groups": cg}
            md.append(f"| {a} vs {b} | {g.mean():+.1f} | {ci[0]:+.1f} to {ci[1]:+.1f} | {cg[0]:+.1f} to {cg[1]:+.1f} |")
        md.append("")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "place_groups.md").write_text("\n".join(md), encoding="utf-8")
    (out / "place_groups.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
