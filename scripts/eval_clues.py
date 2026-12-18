"""Does clue reading help? Compare `auto` with and without the clue prior.

Needs, for each test set, the cached `auto` candidates
(scripts/cache_candidates.py) and clue readings (scripts/cache_clues.py):

    python scripts/eval_clues.py --data data/osv5m_sample data/im2gps --out results/clues

How weights are chosen: the clue weight and smoothing are picked by 2-fold
cross-validation. Photos are split in two halves; the best setting on one half
is scored on the other half, and the other way round. So every reported number
comes from photos that did not influence the setting. Street photos and
everyday photos get separate settings, because the router sends them to
different methods.

Also reports how often the clue reader alone names the right country, with
and without listing clues first ("direct").
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geolocate.clues import ClueWeights, neighbour_weights, smoothed
from geolocate.geo import geoguessr_score, haversine_km
from geolocate.rerank import DEFAULT_WEIGHTS, rerank
from geolocate.retrieval import vote
from geolocate.router import country_codes

WEIGHTS = [0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]
SMOOTH = [0.02, 0.1, 0.3]


def load(data: Path, clues_file: str = "clues.jsonl"):
    labels = pd.read_csv(data / "labels.csv", dtype={"id": str})
    cand = dict(np.load(data / "auto_candidates.npz", allow_pickle=False))
    clues = {}
    for line in (data / clues_file).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            clues[r["id"]] = r
    ids = [str(i) for i in cand["ids"]]
    keep = [n for n, i in enumerate(ids) if i in clues]
    labels = labels.set_index("id").loc[[ids[n] for n in keep]].reset_index()
    return labels, cand, keep, clues


def predict_one(cand, n, prior, kind: str, w: ClueWeights):
    """Top-5 (lat, lon) for photo row n, with the clue prior at weight w."""
    if kind == "street":
        latlon, sims = cand["nn_latlon"][n], cand["nn_sims"][n]
        m = neighbour_weights(prior, cand["_nn_cc"][n], w) if (prior and w.weight) else None
        return [tuple(latlon[i]) for i, _ in vote(latlon, sims, 5, multiplier=m)]
    clue_p = smoothed(prior, cand["codes"], w.smooth) if prior else None
    idx, _ = rerank(
        cand["top_idx"][n], cand["top_p"][n], cand["country_p"][n], cand["cc_idx"],
        DEFAULT_WEIGHTS["streetclip"], clue_p, w.weight,
    )
    return [tuple(cand["gallery"][i]) for i in idx[:5]]


def score(labels, cand, rows, priors, kinds, w_street, w_every):
    out = []
    for (_, lab), n, prior, kind in zip(labels.iterrows(), rows, priors, kinds):
        w = w_street if kind == "street" else w_every
        guesses = predict_one(cand, n, prior, kind, w)
        d = [haversine_km(lab.latitude, lab.longitude, la, lo) for la, lo in guesses]
        out.append({"id": lab["id"], "kind": kind, "country": lab.country, "pred_lat": guesses[0][0],
                    "pred_lon": guesses[0][1], "error_km": d[0], "top5_best_km": min(d), "geoguessr": geoguessr_score(d[0])})
    return pd.DataFrame(out)


def summarize(df: pd.DataFrame) -> dict:
    import reverse_geocoder as rg

    pc = [h["cc"] for h in rg.search(list(zip(df.pred_lat, df.pred_lon)), mode=1, verbose=False)]
    e = df.error_km
    return {
        "images": len(df),
        "geoguessr_avg_score": round(float(df.geoguessr.mean())),
        "median_km": round(float(e.median()), 1),
        "country_match": round(float((np.array(pc) == df.country.to_numpy()).mean()), 3),
        "within_25km": round(float((e <= 25).mean()), 3),
        "within_200km": round(float((e <= 200).mean()), 3),
        "within_750km": round(float((e <= 750).mean()), 3),
    }


def best_setting(labels, cand, rows, priors, kinds, part: str):
    """Grid search the weight for one kind of photo; returns (weights, avg score)."""
    sel = [k == part for k in kinds]
    if not any(sel):
        return ClueWeights(0, 0.1), None
    lab = labels[sel]
    r = [x for x, s in zip(rows, sel) if s]
    p = [x for x, s in zip(priors, sel) if s]
    k = [part] * len(r)
    best = None
    for wt, sm in itertools.product(WEIGHTS, SMOOTH):
        w = ClueWeights(wt, sm)
        s = score(lab, cand, r, p, k, w, w).geoguessr.mean()
        if best is None or s > best[1] + 1e-9:
            best = (w, s)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/osv5m_sample", "data/im2gps"])
    ap.add_argument("--prior", choices=["clues", "direct"], default="clues")
    ap.add_argument("--out", default="results/clues")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clues-file", default="clues.jsonl", help="e.g. clues_Qwen3.5-4B.jsonl")
    ap.add_argument("--only-ids-from", default=None, help="restrict to photos also in this clues file (fair model comparison)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    md = [f"# Clue reading: does it help? (prior: {args.prior}, {args.clues_file})", ""]
    for d in map(Path, args.data):
        labels, cand, rows, clues = load(d, args.clues_file)
        if args.only_ids_from:
            other = {json.loads(x)["id"] for x in (d / args.only_ids_from).read_text().splitlines() if x.strip()}
            keep = [k for k, i in enumerate(labels.id) if i in other]
            labels, rows = labels.iloc[keep].reset_index(drop=True), [rows[k] for k in keep]
        cand["_nn_cc"] = [country_codes(ll) if n in set(rows) else None for n, ll in enumerate(cand["nn_latlon"])]
        thr = float(cand["threshold"])
        kinds = ["street" if cand["street_p"][n] >= thr else "everyday" for n in rows]
        priors = [clues[i][args.prior] for i in labels.id]

        # Clue reader alone: is its top country right?
        top = [max(p, key=p.get) for p in priors]
        vlm_acc = float(np.mean(np.array(top) == labels.country.to_numpy()))
        top_direct = [max(clues[i]["direct"], key=clues[i]["direct"].get) for i in labels.id]
        top_clues = [max(clues[i]["clues"], key=clues[i]["clues"].get) for i in labels.id]

        base = score(labels, cand, rows, [None] * len(rows), kinds, ClueWeights(0), ClueWeights(0))

        # 2-fold cross-validation.
        rng = np.random.default_rng(args.seed)
        fold = rng.permutation(len(rows)) % 2
        parts, chosen = [], []
        for f in (0, 1):
            tr, te = fold != f, fold == f
            sub = lambda xs, m: [x for x, s in zip(xs, m) if s]  # noqa: E731
            ws, _ = best_setting(labels[tr], cand, sub(rows, tr), sub(priors, tr), sub(kinds, tr), "street")
            we, _ = best_setting(labels[tr], cand, sub(rows, tr), sub(priors, tr), sub(kinds, tr), "everyday")
            chosen.append({"street": ws.__dict__, "everyday": we.__dict__})
            parts.append(score(labels[te], cand, sub(rows, te), sub(priors, te), sub(kinds, te), ws, we))
        cv = pd.concat(parts).set_index("id").loc[labels.id].reset_index()

        # Weights tuned on all photos of this set (what we'd ship), for reference.
        ws_all, _ = best_setting(labels, cand, rows, priors, kinds, "street")
        we_all, _ = best_setting(labels, cand, rows, priors, kinds, "everyday")

        best_all = score(labels, cand, rows, priors, kinds, ws_all, we_all)

        diff = cv.geoguessr.to_numpy() - base.geoguessr.to_numpy()
        boot = np.random.default_rng(1).choice(diff, (2000, len(diff))).mean(1)
        s = {
            "images": len(rows),
            "street_photos": int(sum(k == "street" for k in kinds)),
            "clue_reader_top1_country": round(vlm_acc, 3),
            "clue_reader_top1_country_with_clues": round(float(np.mean(np.array(top_clues) == labels.country.to_numpy())), 3),
            "clue_reader_top1_country_direct": round(float(np.mean(np.array(top_direct) == labels.country.to_numpy())), 3),
            "auto": summarize(base),
            "auto_plus_clues_cv": summarize(cv),
            "auto_plus_clues_best_in_sample": summarize(best_all),
            "geoguessr_gain": round(float(diff.mean()), 1),
            "geoguessr_gain_95ci": [round(float(np.percentile(boot, 2.5)), 1), round(float(np.percentile(boot, 97.5)), 1)],
            "cv_chosen_weights": chosen,
            "weights_tuned_on_all": {"street": ws_all.__dict__, "everyday": we_all.__dict__},
            "seconds_per_image_clue_reader": round(float(np.mean([clues[i]["seconds"] for i in labels.id])), 1),
        }
        report[d.name] = s
        cv.to_csv(out / f"{d.name}_{args.prior}_predictions.csv", index=False)
        a, c, b = s["auto"], s["auto_plus_clues_cv"], s["auto_plus_clues_best_in_sample"]
        md += [
            f"## {d.name} ({s['images']} photos, {s['street_photos']} routed as street photos)",
            "",
            "| | GeoGuessr avg | Median km | Country | ≤25 km | ≤200 km | ≤750 km |",
            "|---|---|---|---|---|---|---|",
            f"| auto (current default) | {a['geoguessr_avg_score']:,} | {a['median_km']:,} | {a['country_match']:.1%} | {a['within_25km']:.1%} | {a['within_200km']:.1%} | {a['within_750km']:.1%} |",
            f"| auto + clues (2-fold CV) | {c['geoguessr_avg_score']:,} | {c['median_km']:,} | {c['country_match']:.1%} | {c['within_25km']:.1%} | {c['within_200km']:.1%} | {c['within_750km']:.1%} |",
            f"| auto + clues, best weight picked on these same photos (optimistic) | {b['geoguessr_avg_score']:,} | {b['median_km']:,} | {b['country_match']:.1%} | {b['within_25km']:.1%} | {b['within_200km']:.1%} | {b['within_750km']:.1%} |",
            "",
            f"GeoGuessr gain per photo: {s['geoguessr_gain']:+} (95% bootstrap CI {s['geoguessr_gain_95ci'][0]:+} to {s['geoguessr_gain_95ci'][1]:+}).",
            f"Clue reader alone names the right country: {s['clue_reader_top1_country_with_clues']:.1%} after listing clues, "
            f"{s['clue_reader_top1_country_direct']:.1%} answering directly. ~{s['seconds_per_image_clue_reader']} s/photo on 4 CPU cores.",
            f"Weights chosen per fold: {chosen}. Tuned on all photos: street {ws_all}, everyday {we_all}.",
            "",
        ]
    (out / f"summary_{args.prior}.json").write_text(json.dumps(report, indent=2))
    (out / f"summary_{args.prior}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
