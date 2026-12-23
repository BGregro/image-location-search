"""Do the clue reader's country and place names help the MP16 reranker?

    python scripts/cache_clue_text.py run ...      # first (see there), on im2gps3k and im2gps
    python scripts/eval_clue_rerank.py             # results/clue_rerank/tables.md, summary.json
    python scripts/eval_clue_rerank.py --save-model places

Uses only caches. Rows, on the same photos:
  auto; shipped (mp16_rerank.npz, trained on all of im2gps3k, so in-sample on
  these photos); retrained (same features, trained on these photos only);
  clues (+ clue features); places (+ place names read in the photo as candidates).
The last three use 5-fold cross-validation split by photographer. Gains are
paired per photo against "retrained". Im2GPS: trained on all the clue photos.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import eval_mp16_rerank as R
from cache_clue_text import cached
from eval_everyday import bootstrap_range, header, row_md, summarize
from eval_place_mp16 import cluster_range
from geolocate.clue_rerank import (CLUE_FEATURES, PLACE_FEATURE, PhotoDensity, clue_features, photo_candidates,
                                   rank_places)
from geolocate.geo import geoguessr_score
from geolocate.mp16 import latlon_table
from geolocate.mp16_rerank import FEATURES, RADIUS_KM, LinearScorer
from geolocate.same_place import cross_km

NAMES = {"auto": "1. auto", "shipped": "2. mp16 reranker as shipped", "retrained": "3. retrained, no clues",
         "clues": "4. + clue features", "places": "5. + clue features + place-name candidates"}
LEARNED = ("retrained", "clues", "places")


def countries_of_im2gps() -> dict:
    """Country answers cached for PR #6 (same prompt and model), id -> distribution."""
    p = Path("results/clues/readings_im2gps_Qwen3.5-2B.jsonl")
    return {r["id"]: r["clues"] for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}


def prepare(d: Path, density) -> dict:
    import reverse_geocoder as rg

    ds = R.prepare(d)
    cand = dict(np.load(d / "auto_candidates.npz"))
    clue = cached(d)
    old = countries_of_im2gps() if d.name == "im2gps" else {}
    ids = ds["labels"].id.astype(str).tolist()
    keep = [n for n, i in enumerate(ids) if i in clue]
    photos = [ds["photos"][n] for n in keep]
    codes = list(cand["codes"])
    for p, n in zip(photos, keep):
        r = clue[ids[n]]
        p["country_p"] = r.get("country_p") or old[ids[n]]
        p["has_text"], p["has_place"] = bool(r["text"]), bool(r["places"])
        p["pl_ll"], p["pl_dens"] = rank_places(r["places"], p["country_p"], density)
        p["cands"], p["f"], p["is_place"] = photo_candidates(p["a_ll"], p["a_p"], p["m_ll"], p["m_p"],
                                                             p["nb_ll"], p["nb_s"], p["pl_ll"])
    ccs = iter(h["cc"] for h in rg.search([tuple(map(float, x)) for p in photos for x in p["cands"]], mode=1, verbose=False))
    col = {c: i for i, c in enumerate(codes)}
    for p in photos:
        p["cc"] = [next(ccs) for _ in p["cands"]]
        cp = cand["country_p"][p["n"]]
        p["f"][:, FEATURES.index("country_logp")] = np.log(np.array([cp[col[c]] if c in col else 0.0 for c in p["cc"]]) + 1e-6)
        cf = clue_features(p["cands"], p["f"], p["cc"], p["country_p"], codes[int(np.argmax(cp))], p["has_text"],
                           p["pl_ll"], p["pl_dens"])
        p["fc"] = np.column_stack([p["f"], cf, p["is_place"].astype(float)])
        p["dist"] = cross_km(ds["truth"][p["n"]][None], p["cands"])[0]
    return {"photos": photos, "labels": ds["labels"].iloc[keep].reset_index(drop=True)}


def view(p, row):
    """(features, candidate indices) that a row's model sees."""
    idx = np.arange(len(p["cands"])) if row == "places" else np.flatnonzero(~p["is_place"])
    f = p["f"] if row == "retrained" else p["fc"] if row == "places" else p["fc"][:, :-1]
    return f[idx], idx


def fit(photos, row) -> LinearScorer:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    ev = [p for p in photos if p["kind"] == "everyday"]
    x = np.concatenate([view(p, row)[0] for p in ev])
    y = np.concatenate([p["dist"][view(p, row)[1]] <= RADIUS_KM for p in ev]).astype(int)
    sc = StandardScaler().fit(x)
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(x), y)
    return LinearScorer(sc.mean_, sc.scale_, lr.coef_[0], lr.intercept_[0])


def picks(photos, scorer, row) -> list[int]:
    out = []
    for p in photos:
        if p["kind"] != "everyday" or scorer is None:
            out.append(0)
            continue
        f, idx = view(p, row)
        out.append(int(idx[np.argmax(scorer.score(f))]))
    return out


def report(name, ds, got, md, rep) -> None:
    photos, lab = ds["photos"], ds["labels"]
    authors = lab.id.str.rsplit("_", n=1).str[1].to_numpy()
    km = {m: np.array([p["dist"][i] for p, i in zip(photos, got[m])]) for m in NAMES}
    cc = {m: np.array([p["cc"][i] for p, i in zip(photos, got[m])]) for m in NAMES}
    sc = {m: np.array([geoguessr_score(e) for e in km[m]]) for m in NAMES}
    place, text = np.array([p["has_place"] for p in photos]), np.array([p["has_text"] for p in photos])
    for sub, mask in {"all": np.ones(len(photos), bool), "a place name was read": place,
                      "text but no place name": text & ~place, "no text": ~text}.items():
        if mask.sum() < 10:
            continue
        r = rep[f"{name}: {sub}"] = {}
        md += [f"## {name}: {sub} ({int(mask.sum())} photos)", ""] + header()
        for m in NAMES:
            r[m] = summarize(km[m][mask], cc[m][mask], lab.country.to_numpy()[mask])
            md.append(row_md(NAMES[m], r[m]))
        md += ["", "| GeoGuessr per photo vs row 3 | gain | 95% range | resampling photographers | guesses changed |", "|---|---|---|---|---|"]
        for m in NAMES:
            if m == "retrained":
                continue
            g = (sc[m] - sc["retrained"])[mask]
            ci, ca = bootstrap_range(g), cluster_range(g, authors[mask])
            r[m] |= {"gain": round(float(g.mean()), 1), "ci": ci, "ci_photographers": ca}
            changed = np.mean(np.abs(km[m] - km["retrained"])[mask] > 1)
            md.append(f"| {NAMES[m]} | {g.mean():+.1f} | {ci[0]:+.1f} to {ci[1]:+.1f} | {ca[0]:+.1f} to {ca[1]:+.1f} | {changed:.0%} |")
        md.append("")


def main() -> None:
    from sklearn.model_selection import GroupKFold

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/im2gps3k")
    ap.add_argument("--test", default="data/im2gps")
    ap.add_argument("--neighbours", default="mp16_neighbours_compact512.jsonl", help="as the shipped mp16 method searches")
    ap.add_argument("--out", default="results/clue_rerank")
    ap.add_argument("--save-model", choices=["clues", "places"], help="write src/geolocate/clue_rerank.npz")
    args = ap.parse_args()
    R.NEIGHBOURS = args.neighbours
    density = PhotoDensity(latlon_table())
    tr = prepare(Path(args.train), density)
    photos = tr["photos"]
    authors = tr["labels"].id.str.rsplit("_", n=1).str[1].to_numpy()
    got = {"auto": [0] * len(photos), "shipped": picks(photos, LinearScorer.load(), "retrained")}
    for row in LEARNED:
        got[row] = [0] * len(photos)
        for a, b in GroupKFold(n_splits=5).split(np.zeros(len(photos)), groups=authors):
            for i, v in zip(b, picks([photos[i] for i in b], fit([photos[i] for i in a], row), row)):
                got[row][i] = v
    street = sum(p["kind"] != "everyday" for p in photos)
    reach = {m: np.mean([p["dist"][view(p, m)[1]].min() <= RADIUS_KM for p in photos]) for m in ("clues", "places")}
    md = ["# Clues and place names in the MP16 reranker", "",
          f"{len(photos)} outdoor im2gps3k photos by {len(set(authors))} photographers; {street} are routed as street photos and keep "
          f"auto in every row. Text read in {sum(p['has_text'] for p in photos)}, a place name in {sum(p['has_place'] for p in photos)}. "
          f"A candidate within 25 km exists for {reach['clues']:.1%} of photos, with place-name candidates {reach['places']:.1%}.", ""]
    rep: dict = {"reach": reach}
    report("im2gps3k, 5-fold CV by photographer", tr, got, md, rep)
    full = {row: fit(photos, row) for row in LEARNED}
    if (Path(args.test) / "labels.csv").exists() and cached(Path(args.test)):
        te = prepare(Path(args.test), density)
        ph = te["photos"]
        report("Im2GPS (trained on the im2gps3k photos)", te,
               {"auto": [0] * len(ph), "shipped": picks(ph, LinearScorer.load(), "retrained"),
                **{row: picks(ph, full[row], row) for row in LEARNED}}, md, rep)
    names = FEATURES + CLUE_FEATURES + (PLACE_FEATURE,)
    md += ["Coefficients (standardised features):", "", "| feature | retrained | clues | places |", "|---|---|---|---|"]
    for i, n in enumerate(names):
        md.append(f"| {n} | " + " | ".join(f"{full[r].coef[i]:+.3f}" if i < len(full[r].coef) else "–" for r in LEARNED) + " |")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    print("\n".join(md))
    if args.save_model:
        m = full[args.save_model]
        np.savez("src/geolocate/clue_rerank.npz", mean=m.mean, scale=m.scale, coef=m.coef, intercept=m.intercept,
                 features=np.array(names[: len(m.coef)]))


if __name__ == "__main__":
    main()
