"""Does zooming in help? Compare `auto` with and without the zoom-in step.

Needs, for each test set, the cached zoom neighbourhoods (scripts/cache_zoom.py):

    python scripts/eval_zoom.py --data data/osv5m_sample data/im2gps --out results/zoom

How settings are chosen: the zoom weight and snap threshold are picked by
2-fold cross-validation, separately for street and everyday photos (the
router sends them to different methods). Photos are split in two halves; the
best setting on one half is scored on the other half, and the other way
round, so no reported number comes from a photo that influenced its own
setting. The `auto` row is computed from the same cached guesses with zoom
switched off, so both rows cover exactly the same photos.

Snap thresholds are not fixed numbers but percentiles of the best local
similarity on the tuning half, because the similarity scale depends on the
embedding model.

The settings tuned on all photos are printed at the end: copy them into
ZoomSettings in src/geolocate/zoom.py.
"""

from __future__ import annotations

import sys
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geolocate.geo import geoguessr_score, haversine_km
from geolocate.zoom import zoom_rerank

WEIGHTS = [0, 1, 2, 5, 10, 20, 50]
SNAP_PERCENTILES = [None, 50, 75, 90, 95, 99]


def load(data: Path):
    labels = pd.read_csv(data / "labels.csv", dtype={"id": str}).set_index("id")
    rows = [json.loads(x) for x in (data / "zoom_candidates.jsonl").read_text().splitlines() if x.strip()]
    for r in rows:
        lab = labels.loc[r["id"]]
        r["truth"] = (float(lab.latitude), float(lab.longitude))
        r["country"] = lab.country
        r["latlon"] = np.array([[g["lat"], g["lon"]] for g in r["guesses"]])
        r["probs"] = np.array([g["prob"] for g in r["guesses"]])
        loc = [np.array(g["local"], dtype=np.float64).reshape(-1, 3) for g in r["guesses"]]
        r["local_latlon"] = [a[:, :2] for a in loc]
        r["local_sims"] = [a[:, 2] for a in loc]
        r["best_sim"] = max((s.max() for s in r["local_sims"] if len(s)), default=np.nan)
    return rows


def snap_value(rows, pct):
    if pct is None:
        return None
    best = [r["best_sim"] for r in rows if not np.isnan(r["best_sim"])]
    return float(np.percentile(best, pct)) if best else None


def predict(r, weight, snap):
    _, latlon, _ = zoom_rerank(r["latlon"], r["probs"], r["local_latlon"], r["local_sims"], weight, snap)
    return latlon


def score(rows, settings: dict) -> pd.DataFrame:
    """settings: kind -> (weight, snap threshold)."""
    out = []
    for r in rows:
        w, snap = settings[r["kind"]]
        latlon = predict(r, w, snap)
        d = [haversine_km(*r["truth"], la, lo) for la, lo in latlon]
        out.append({"id": r["id"], "kind": r["kind"], "country": r["country"], "pred_lat": latlon[0][0], "pred_lon": latlon[0][1],
                    "error_km": d[0], "top5_best_km": min(d), "geoguessr": geoguessr_score(d[0])})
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
        "within_1km": round(float((e <= 1).mean()), 3),
        "within_25km": round(float((e <= 25).mean()), 3),
        "within_200km": round(float((e <= 200).mean()), 3),
        "within_750km": round(float((e <= 750).mean()), 3),
    }


def best_setting(rows, kind: str):
    """Grid search (weight, snap percentile) for one kind of photo. Returns ((weight, snap), pct, avg score)."""
    part = [r for r in rows if r["kind"] == kind]
    if not part:
        return (0.0, None), None, None
    best = None
    for w, pct in itertools.product(WEIGHTS, SNAP_PERCENTILES):
        snap = snap_value(part, pct)
        if pct is not None and snap is None:
            continue
        s = score(part, {kind: (w, snap)}).geoguessr.mean()
        if best is None or s > best[2] + 1e-9:  # ties keep the simpler (earlier) setting
            best = ((w, snap), pct, s)
    return best


def row_md(name, s):
    return (f"| {name} | {s['geoguessr_avg_score']:,} | {s['median_km']:,} | {s['country_match']:.1%} | {s['within_1km']:.1%} "
            f"| {s['within_25km']:.1%} | {s['within_200km']:.1%} | {s['within_750km']:.1%} |")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # the tables use ≤, which the Windows console code page lacks
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/osv5m_sample", "data/im2gps"])
    ap.add_argument("--out", default="results/zoom")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report, md, everything = {}, ["# Zoom in: does it help?", ""], []
    off = {"street": (0.0, None), "everyday": (0.0, None)}
    for d in map(Path, args.data):
        rows = load(d)
        everything += rows
        base = score(rows, off)

        rng = np.random.default_rng(args.seed)
        fold = rng.permutation(len(rows)) % 2
        parts, chosen = [], []
        for f in (0, 1):
            train = [r for r, k in zip(rows, fold) if k != f]
            test = [r for r, k in zip(rows, fold) if k == f]
            picks = {kind: best_setting(train, kind) for kind in ("street", "everyday")}
            chosen.append({k: {"weight": v[0][0], "snap_sim": v[0][1], "snap_percentile": v[1]} for k, v in picks.items()})
            parts.append(score(test, {k: v[0] for k, v in picks.items()}))
        cv = pd.concat(parts).set_index("id").loc[base.id].reset_index()

        diff = cv.geoguessr.to_numpy() - base.geoguessr.to_numpy()
        boot = np.random.default_rng(1).choice(diff, (2000, len(diff))).mean(1)
        s = {
            "images": len(rows),
            "street_photos": int(sum(r["kind"] == "street" for r in rows)),
            "auto": summarize(base),
            "auto_plus_zoom_cv": summarize(cv),
            "geoguessr_gain": round(float(diff.mean()), 1),
            "geoguessr_gain_95ci": [round(float(np.percentile(boot, 2.5)), 1), round(float(np.percentile(boot, 97.5)), 1)],
            "top_guess_changed": int((np.hypot(cv.pred_lat - base.pred_lat, cv.pred_lon - base.pred_lon) > 1e-6).sum()),
            "cv_chosen_settings": chosen,
            "seconds_per_image_first_run": round(float(np.mean([r["seconds"] for r in rows])), 1),
            "local_photos_per_guess": round(float(np.mean([len(s) for r in rows for s in r["local_sims"]])), 1),
        }
        report[d.name] = s
        cv.to_csv(out / f"{d.name}_zoom_predictions.csv", index=False)
        md += [
            f"## {d.name} ({s['images']} photos, {s['street_photos']} routed as street photos)",
            "",
            "| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km |",
            "|---|---|---|---|---|---|---|---|",
            row_md("auto (current default)", s["auto"]),
            row_md("auto + zoom (2-fold CV)", s["auto_plus_zoom_cv"]),
            "",
            f"GeoGuessr gain per photo: {s['geoguessr_gain']:+} (95% bootstrap CI {s['geoguessr_gain_95ci'][0]:+} to {s['geoguessr_gain_95ci'][1]:+}). "
            f"Top guess changed on {s['top_guess_changed']} of {s['images']} photos.",
            f"~{s['local_photos_per_guess']} Mapillary photos per guess; {s['seconds_per_image_first_run']} s/photo on the first run (fetching + embedding; cached after).",
            f"Settings chosen per fold: {chosen}.",
            "",
        ]

    # What we'd ship: tuned on all photos of all sets, per kind.
    ship = {kind: best_setting(everything, kind) for kind in ("street", "everyday")}
    report["weights_tuned_on_all"] = {k: {"weight": v[0][0], "snap_sim": v[0][1], "snap_percentile": v[1]} for k, v in ship.items()}
    md += ["## Settings tuned on all photos (copy into ZoomSettings)", "", f"`{report['weights_tuned_on_all']}`", ""]
    (out / "summary_zoom.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "summary_zoom.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
