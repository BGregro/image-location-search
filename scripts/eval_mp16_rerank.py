"""Combine auto and the MP16 lookup more cleverly: a learned reranker vs the fixed weight.

Uses only caches: <data>/auto_candidates.npz and <data>/mp16_neighbours.jsonl.

    python scripts/eval_mp16_rerank.py                  # results/mp16_rerank/summary.{md,json}
    python scripts/eval_mp16_rerank.py --save-model     # also writes src/geolocate/mp16_rerank.npz

Candidates per everyday photo: auto's top 5 and MP16's top 5 vote clusters.
Street-routed photos always keep auto (the shipped street weight is 0).
Methods compared:
- auto
- auto + mp16 (fixed 0.2): mp16.combine_ranked, as shipped in --method mp16
- rule: MP16's top cluster when >= k of its top-10 neighbours lie within 25 km
  and the top-1 similarity >= s, else auto (k, s tuned on the training photos)
- logistic regression / gradient boosting: predict "candidate within 25 km of
  the truth" from mp16_rerank.FEATURES, pick the highest-scoring candidate

im2gps3k: 5-fold cross-validation split by photographer (the Flickr owner id
at the end of each photo id), so nobody's photos are in both training and
test. Im2GPS and the OSV-5M sample: train on all of im2gps3k, test there.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from eval_everyday import OUTDOOR, bootstrap_range, header, load, method_guesses, row_md, summarize
from geolocate.geo import geoguessr_score
from geolocate.mp16 import combine_ranked, mp16_vote
from geolocate.mp16_rerank import FEATURES, RADIUS_KM, LinearScorer, candidate_features
from geolocate.same_place import cross_km

FIXED_W = 0.2
RULE_K = range(1, 11)
RULE_S = np.round(np.arange(1.90, 3.0, 0.025), 3)  # top-1 similarity of G3 vectors (norm sqrt 3) runs ~1.9-3.0


NEIGHBOURS = "mp16_neighbours.jsonl"


def prepare(d: Path, neighbours: str | None = None) -> dict:
    """Per photo: candidates, features, distance of each candidate to the truth."""
    import reverse_geocoder as rg

    labels, cand = load(d)
    nb = {r["id"]: r for r in map(json.loads, (d / (neighbours or NEIGHBOURS)).read_text().splitlines())}
    truth = labels[["latitude", "longitude"]].to_numpy(float)
    col = {c: i for i, c in enumerate(cand["codes"])}
    photos = []
    for n, img_id in enumerate(labels.id):
        kind, a_ll, a_p = method_guesses(cand, n, "auto")
        r = nb[str(img_id)]
        nb_ll, nb_s = np.array(r["latlon"], float), np.array(r["sims"], float)
        m_ll, m_p = mp16_vote(nb_ll, nb_s, 5)
        photos.append({"kind": kind, "a_ll": a_ll, "a_p": a_p / max(a_p.sum(), 1e-12), "m_ll": m_ll,
                       "m_p": m_p / max(m_p.sum(), 1e-12), "nb_ll": nb_ll, "nb_s": nb_s, "n": n})
    pts = np.concatenate([np.concatenate([p["a_ll"], p["m_ll"]]) for p in photos])
    ccs = [h["cc"] for h in rg.search([tuple(map(float, x)) for x in pts], mode=1, verbose=False)]
    at = 0
    for p in photos:
        k = len(p["a_ll"]) + len(p["m_ll"])
        cp = cand["country_p"][p["n"]]
        clp = np.log(np.array([cp[col[c]] if c in col else 0.0 for c in ccs[at:at + k]]) + 1e-6)
        p["cc"] = ccs[at:at + k]
        at += k
        p["cands"], p["f"] = candidate_features(p["a_ll"], p["a_p"], p["m_ll"], p["m_p"], p["nb_ll"], p["nb_s"], clp)
        p["dist"] = cross_km(truth[p["n"]][None], p["cands"])[0]
        cands, _, order = combine_ranked(p["a_ll"], p["a_p"], p["m_ll"], p["m_p"], FIXED_W, RADIUS_KM)
        p["fixed"] = int(order[0])
    return {"labels": labels, "photos": photos, "truth": truth}


def rule_pick(p, k, s) -> int:
    na = len(p["a_ll"])
    if p["kind"] != "everyday" or len(p["m_ll"]) == 0:
        return 0
    near10 = cross_km(p["m_ll"][:1], p["nb_ll"][:10])[0] <= RADIUS_KM
    return na if (near10.sum() >= k and p["nb_s"][0] >= s) else 0


def score_of(photos, picks) -> np.ndarray:
    return np.array([geoguessr_score(p["dist"][i]) for p, i in zip(photos, picks)])


def fit_rule(photos):
    best, arg = -1.0, (11, 1.0)
    for k in RULE_K:
        for s in RULE_S:
            v = score_of(photos, [rule_pick(p, k, s) for p in photos]).mean()
            if v > best + 1e-9:
                best, arg = v, (k, float(s))
    return arg


def train_xy(photos):
    ev = [p for p in photos if p["kind"] == "everyday"]
    x = np.concatenate([p["f"] for p in ev])
    y = np.concatenate([p["dist"] <= RADIUS_KM for p in ev]).astype(int)
    return x, y


def fit_lr(photos, c=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    x, y = train_xy(photos)
    sc = StandardScaler().fit(x)
    lr = LogisticRegression(C=c, max_iter=2000).fit(sc.transform(x), y)
    return LinearScorer(sc.mean_, sc.scale_, lr.coef_[0], lr.intercept_[0])


def fit_hgb(photos, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier

    x, y = train_xy(photos)
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=seed).fit(x, y)


def model_picks(photos, scorer) -> list[int]:
    out = []
    for p in photos:
        if p["kind"] != "everyday":
            out.append(0)
            continue
        s = scorer.score(p["f"]) if hasattr(scorer, "score") and not hasattr(scorer, "predict_proba") else scorer.predict_proba(p["f"])[:, 1]
        out.append(int(np.argmax(s)))
    return out


def all_methods(train, test) -> dict:
    k, s = fit_rule(train)
    return {"auto": [0] * len(test), "fixed": [p["fixed"] if p["kind"] == "everyday" else 0 for p in test],
            "rule": [rule_pick(p, k, s) for p in test], "lr": model_picks(test, fit_lr(train)),
            "hgb": model_picks(test, fit_hgb(train)), "_rule_params": (k, s)}


NAMES = {"auto": "auto (default)", "fixed": f"auto + mp16 (fixed {FIXED_W})", "rule": "rule baseline",
         "lr": "learned reranker (logistic regression)", "hgb": "learned reranker (gradient boosting)"}


def report(name, ds, picks, md, rep, note=""):
    photos, labels = ds["photos"], ds["labels"]
    subsets = {"all": np.ones(len(photos), bool)}
    if "prob_indoor" in labels:
        subsets[f"outdoor (prob_indoor < {OUTDOOR})"] = labels.prob_indoor.to_numpy() < OUTDOOR
    sc = {m: score_of(photos, picks[m]) for m in NAMES}
    out = {}
    for sub, mask in subsets.items():
        r = out[sub] = {}
        md += [f"## {name}: {sub}, {int(mask.sum())} photos{note}", ""] + header()
        for m, label in NAMES.items():
            err = np.array([p["dist"][i] for p, i in zip(photos, picks[m])])[mask]
            cc = np.array([p["cc"][i] for p, i in zip(photos, picks[m])])[mask]
            r[m] = summarize(err, cc, labels.country.to_numpy()[mask])
            md.append(row_md(label, r[m]))
        md.append("")
        md.append("| gain per photo (95% bootstrap range) | vs auto | vs auto + mp16 (fixed) |")
        md.append("|---|---|---|")
        for m in ("fixed", "rule", "lr", "hgb"):
            ga, gf = (sc[m] - sc["auto"])[mask], (sc[m] - sc["fixed"])[mask]
            r[m]["gain_vs_auto"], r[m]["gain_vs_auto_95ci"] = round(float(ga.mean()), 1), bootstrap_range(ga)
            r[m]["gain_vs_fixed"], r[m]["gain_vs_fixed_95ci"] = round(float(gf.mean()), 1), bootstrap_range(gf)
            fmt = lambda g, ci: f"{g:+.1f} ({ci[0]:+.1f} to {ci[1]:+.1f})"
            md.append(f"| {NAMES[m]} | {fmt(r[m]['gain_vs_auto'], r[m]['gain_vs_auto_95ci'])} | "
                      + ("–" if m == "fixed" else fmt(r[m]["gain_vs_fixed"], r[m]["gain_vs_fixed_95ci"])) + " |")
        md.append("")
    rep[name] = out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/im2gps3k")
    ap.add_argument("--test", nargs="+", default=["data/im2gps", "data/osv5m_sample"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="results/mp16_rerank")
    ap.add_argument("--neighbours", default="mp16_neighbours.jsonl", help="neighbour file in each data folder, e.g. mp16_neighbours_compact512.jsonl")
    ap.add_argument("--save-model", action="store_true", help="write the logistic regression trained on all of --train")
    args = ap.parse_args()
    global NEIGHBOURS
    NEIGHBOURS = args.neighbours
    from sklearn.model_selection import GroupKFold

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = prepare(Path(args.train))
    photos = tr["photos"]
    authors = tr["labels"].id.astype(str).str.rsplit("_", n=1).str[1].to_numpy()
    picks = {m: [0] * len(photos) for m in NAMES}
    fold_info = []
    for f, (a, b) in enumerate(GroupKFold(n_splits=args.folds).split(np.zeros(len(photos)), groups=authors)):
        res = all_methods([photos[i] for i in a], [photos[i] for i in b])
        fold_info.append({"fold": f, "test_photos": len(b), "test_authors": int(len(set(authors[b]))), "rule_k_s": res["_rule_params"]})
        for m in NAMES:
            for i, v in zip(b, res[m]):
                picks[m][i] = v
    md = ["# auto + MP16: learned reranker vs the fixed weight", "",
          f"Candidates per everyday photo: auto's top 5 and MP16's top 5 vote clusters. Street-routed photos keep auto. "
          f"{Path(args.train).name}: {args.folds}-fold cross-validation split by photographer ({len(set(authors))} photographers). "
          f"Other sets: trained on all of {Path(args.train).name}.", ""]
    rep = {"folds": fold_info}
    report(f"{Path(args.train).name} ({args.folds}-fold CV by photographer)", tr, picks, md, rep)

    full = all_methods(photos, photos[:1])
    lr = fit_lr(photos)
    rep["rule_trained_on_all"] = full["_rule_params"]
    rep["lr_coefficients"] = dict(zip(FEATURES, np.round(lr.coef, 3).tolist()))
    for d in map(Path, args.test):
        ds = prepare(d)
        report(f"{d.name} (trained on all of {Path(args.train).name})", ds, all_methods(photos, ds["photos"]), md, rep)
    md += [f"Rule thresholds per fold (k of top-10 within 25 km, top-1 similarity): {[fi['rule_k_s'] for fi in fold_info]}; "
           f"on all of {Path(args.train).name}: {full['_rule_params']}.", "",
           "Logistic regression coefficients (standardised features, trained on all of im2gps3k):", "",
           "| feature | coefficient |", "|---|---|"] + [f"| {k} | {v:+.3f} |" for k, v in rep["lr_coefficients"].items()] + [""]
    (out / "summary.json").write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    if args.save_model:
        lr.save()
        print("saved src/geolocate/mp16_rerank.npz")


if __name__ == "__main__":
    main()
