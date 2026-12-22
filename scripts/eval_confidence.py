"""How honest is the confidence of geolocate-place / geolocate-collection on masked photos?

    python scripts/cache_masked_evidence.py     # first
    python scripts/eval_confidence.py           # results/clue_rerank/confidence.md

The 600 people photos of im2gps3k (scripts/prepare_people_set.py), masked with
grey and unmasked, method auto, as single photos and as groups (same
photographer, within 1 km, 2-5 photos). Groups are handled as in the collection
tool: MegaLoc splits them into views, photos of one view are pooled, views are
fused. The tool's own functions compute the evidence share and the label.

"Before" is the evidence share itself, which used to be printed as confidence.
"After" is the logistic calibration of geolocate/calibration.py on that share and
the masked fraction, here out of fold (5 folds split by photographer, mean of 10
splits). --check then tests the shipped numbers on photos they were not fitted on.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from cache_masked_evidence import load_rows, people_groups
from eval_place_mp16 import auto_evidence
from geolocate.calibration import CLIP, calibrate
from geolocate.collection import CollectionSettings, confidence_label, group, pool
from geolocate.same_place import DEFAULT_SETTINGS, Evidence, cross_km, describe


def masked_evidence(data: Path) -> dict[str, Evidence]:
    out = {}
    for f in sorted((data / "evidence_grey").glob("[0-9]*[0-9].npz")):
        z = np.load(f)
        ends = np.cumsum(z["n"])
        for i, k, a, b in zip(z["ids"], z["kind"], ends - z["n"], ends):
            out[str(i)] = Evidence(z["latlon"][a:b].astype(float), z["weight"][a:b], str(k))
    return out


def original_evidence(src: Path, ids) -> dict[str, Evidence]:
    cand = dict(np.load(src / "auto_candidates.npz"))
    at = {str(i): n for n, i in enumerate(cand["ids"])}
    return {i: auto_evidence(cand, at[i]) for i in ids}


def outcome(evs, truth, n_photos) -> dict:
    g = describe([str(i) for i in range(len(evs))], evs, DEFAULT_SETTINGS, top_k=1, geocode=False)
    fit = float(np.mean([p.verdict == "fits" for p in g.photos]))
    return {"conf": g.evidence_share, "fit": fit, "scenes": len(evs), "photos": n_photos, "lat": g.lat, "lon": g.lon,
            "km": float(cross_km([[g.lat, g.lon]], [truth])[0, 0])}


def build(data: Path, src: Path) -> dict[str, list[dict]]:
    """'single'/'group' + ' masked'/' unmasked' -> one record per photo or group."""
    import reverse_geocoder as rg

    rows = load_rows(data)
    grey = masked_evidence(data)
    rows = [r for r in rows if r["id"] in grey]
    orig = original_evidence(src, [r["id"] for r in rows])
    truth = [[float(r["latitude"]), float(r["longitude"])] for r in rows]
    frac = [float(r["fraction"]) for r in rows]
    author = [r["id"].rsplit("_", 1)[1] for r in rows]
    z = np.load(data / "megaloc_grey.npz") if (data / "megaloc_grey.npz").exists() else None
    vecs = dict(zip(map(str, z["ids"]), z["vecs"])) if z is not None else {}
    groups = [g for g in people_groups(rows) if all(rows[i]["id"] in vecs for i in g)]
    s = CollectionSettings()
    views = []
    for g in groups:
        photos = [{"sources": []} for _ in g]
        views.append([[g[k] for k in v] for v in group(np.stack([vecs[rows[i]["id"]] for i in g]), photos, s)])
    out = {}
    for name, ev in (("unmasked", orig), ("masked", grey)):
        single = [outcome([ev[r["id"]]], t, 1) | {"frac": f, "author": a, "true_cc": r["country"]}
                  for r, t, f, a in zip(rows, truth, frac, author)]
        multi = [outcome([pool([ev[rows[i]["id"]] for i in v]) for v in vs], truth[g[0]], len(g))
                 | {"frac": float(np.mean([frac[i] for i in g])), "author": author[g[0]], "true_cc": rows[g[0]]["country"]}
                 for g, vs in zip(groups, views)]
        for kind, recs in (("single", single), ("group", multi)):
            ccs = rg.search([(r["lat"], r["lon"]) for r in recs], mode=1, verbose=False) if recs else []
            for r, h in zip(recs, ccs):
                r["cc_ok"] = h["cc"] == r["true_cc"]
                r["label"] = confidence_label(r["conf"], r["fit"], r["scenes"], r["photos"], False)
            out[f"{kind} {name}"] = recs
    return out


def rates(recs) -> str:
    if not recs:
        return "0 | – | – | – | –"
    m = lambda f: np.mean([f(r) for r in recs])
    return (f"{len(recs)} | {m(lambda r: r['conf']):.0%} | {m(lambda r: r['km'] <= 25):.0%} | "
            f"{m(lambda r: r['km'] <= 200):.0%} | {m(lambda r: r['cc_ok']):.0%}")


HEAD = ["| photos | n | mean confidence | ≤25 km | ≤200 km | country |", "|---|---|---|---|---|---|"]


def ece(conf, ok, bins: int = 10) -> float:
    """Expected calibration error over equal-count bins."""
    o = np.argsort(conf, kind="stable")
    return float(sum(len(b) * abs(np.mean(conf[b]) - np.mean(ok[b])) for b in np.array_split(o, bins)) / len(conf))


def log_loss(p, ok) -> float:
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return float(-np.mean(ok * np.log(p) + (1 - ok) * np.log(1 - p)))


def flatten(recs: dict) -> list[dict]:
    """All records with `mf`, the masked fraction the models saw (0 for unmasked photos)."""
    return [r | {"set": k, "mf": r["frac"] if k.endswith(" masked") else 0.0} for k, rs in recs.items() for r in rs]


def design(rows, with_masked: bool = True) -> np.ndarray:
    c = np.clip([r["conf"] for r in rows], CLIP, 1 - CLIP)
    x = [np.log(c / (1 - c))] + ([[r["mf"] for r in rows]] if with_masked else [])
    return np.column_stack(x)


def fit(rows, with_masked: bool = True):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=10).fit(design(rows, with_masked), [r["km"] <= 25 for r in rows])


def out_of_fold(rows, with_masked: bool = True, folds: int = 5, repeats: int = 10) -> np.ndarray:
    authors = np.array([r["author"] for r in rows])
    keys = np.unique(authors)
    p = np.zeros(len(rows))
    for seed in range(repeats):
        fold = dict(zip(keys, np.random.default_rng(seed).permutation(len(keys)) % folds))
        f = np.array([fold[a] for a in authors])
        for k in range(folds):
            m = fit([r for r, t in zip(rows, f != k) if t], with_masked)
            p[f == k] += m.predict_proba(design([r for r, t in zip(rows, f == k) if t], with_masked))[:, 1] / repeats
    return p


def relabel(rows, p) -> list[dict]:
    return [r | {"conf": float(c), "label": confidence_label(float(c), r["fit"], r["scenes"], r["photos"], False)}
            for r, c in zip(rows, p)]


def tables(recs: dict, title: str) -> list[str]:
    md = [f"# {title}", ""]
    for kind in ("single", "group"):
        md += [f"## {title}: {'single photos' if kind == 'single' else 'groups of photos'}", ""]
        for name in ("unmasked", "masked"):
            rs = recs[f"{kind} {name}"]
            conf, ok = np.array([r["conf"] for r in rs]), np.array([r["km"] <= 25 for r in rs], float)
            md += [f"**{name}** (mean confidence {conf.mean():.1%}, within 25 km {ok.mean():.1%}, "
                   f"calibration error {ece(conf, ok):.3f}, log loss {log_loss(conf, ok):.3f})", ""] + HEAD
            for l in ("low", "medium", "high"):
                md.append(f"| label {l} | {rates([r for r in rs if r['label'] == l])} |")
            for lo, hi in ((0, 0.3), (0.3, 0.5), (0.5, 1.01)):
                md.append(f"| confidence {lo:.0%}–{min(hi, 1):.0%} | {rates([r for r in rs if lo <= r['conf'] < hi])} |")
            if kind == "single":
                for d, b in enumerate(np.array_split(np.argsort(conf, kind="stable"), 10), 1):
                    md.append(f"| decile {d} | {rates([rs[i] for i in b])} |")
            if name == "masked":
                for lo, hi in ((0, 0.10), (0.10, 0.25), (0.25, 1.01)):
                    md.append(f"| {lo:.0%}–{min(hi, 1):.0%} masked | {rates([r for r in rs if lo <= r['frac'] < hi])} |")
            md.append("")
    return md


# --- photos the calibration was not fitted on --------------------------------------------


def single_records(cand: dict, ids, truth) -> list[dict]:
    at = {str(i): n for n, i in enumerate(cand["ids"])}
    return [outcome([auto_evidence(cand, at[str(i)])], t, 1) | {"id": str(i)} for i, t in zip(ids, truth)]


def check(src: Path, fitted_authors: set, n: int = 600) -> list[str]:
    """Shipped calibration on: Im2GPS, OSV-5M street photos, im2gps3k photos of other
    photographers, and the mp16 method (reranker out of fold) on those."""
    import pandas as pd
    from sklearn.model_selection import GroupKFold

    import eval_mp16_rerank as R
    from geolocate.same_place import mp16_evidence

    sets = {}
    for name, d in (("Im2GPS, auto", "data/im2gps"), ("OSV-5M street photos, auto", "data/osv5m_sample")):
        f = Path(d) / "auto_candidates.npz"
        if f.exists():
            cand = dict(np.load(f))
            lab = pd.read_csv(Path(d) / "labels.csv", dtype={"id": str})
            lab = lab[lab.id.isin(set(map(str, cand["ids"])))]
            sets[name] = single_records(cand, lab.id, lab[["latitude", "longitude"]].to_numpy(float))
    R.NEIGHBOURS = "mp16_neighbours_compact512.jsonl"
    ds = R.prepare(src)
    photos, truth = ds["photos"], ds["truth"]
    ids = ds["labels"].id.astype(str)
    authors = ids.str.rsplit("_", n=1).str[1].to_numpy()
    others = np.flatnonzero(~np.isin(authors, list(fitted_authors)))
    pick = np.sort(np.random.default_rng(0).permutation(others)[:n])
    cand = dict(np.load(src / "auto_candidates.npz"))
    sets["im2gps3k, other photographers, auto"] = single_records(cand, ids.iloc[pick], truth[pick])
    scores = {}
    for a, b in GroupKFold(n_splits=5).split(np.zeros(len(photos)), groups=authors):
        test = np.intersect1d(b, pick)
        lr = R.fit_lr([photos[i] for i in a])
        scores |= {i: 1 / (1 + np.exp(-lr.score(photos[i]["f"]))) for i in test if photos[i]["kind"] == "everyday"}
    recs = []
    for i in pick:
        e = auto_evidence(cand, photos[i]["n"])
        recs.append(outcome([mp16_evidence(photos[i]["cands"], scores[i], e, 0.5) if i in scores else e], truth[i], 1))
    sets["im2gps3k, other photographers, mp16"] = recs
    md = ["# Check on photos the calibration was not fitted on (single photos, unmasked)", "",
          "| photos | n | within 25 km | mean confidence before → after | calibration error before → after | log loss before → after |",
          "|---|---|---|---|---|---|"]
    for name, rs in sets.items():
        raw, ok = np.array([r["conf"] for r in rs]), np.array([r["km"] <= 25 for r in rs], float)
        new = np.array([calibrate(c) for c in raw])
        md.append(f"| {name} | {len(rs)} | {ok.mean():.0%} | {raw.mean():.0%} → {new.mean():.0%} | "
                  f"{ece(raw, ok):.3f} → {ece(new, ok):.3f} | {log_loss(raw, ok):.3f} → {log_loss(new, ok):.3f} |")
    return md + [""]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/im2gps3k_people")
    ap.add_argument("--src", default="data/im2gps3k")
    ap.add_argument("--out", default="results/clue_rerank")
    ap.add_argument("--rebuild", action="store_true", help="recompute the cached records (about 10 minutes)")
    ap.add_argument("--check", action="store_true", help="also test the shipped calibration on other photos")
    args = ap.parse_args()
    cache = Path(args.data) / "confidence.json"
    if args.rebuild or not cache.exists():
        cache.write_text(json.dumps(build(Path(args.data), Path(args.src))), encoding="utf-8")
    recs = json.loads(cache.read_text(encoding="utf-8"))
    rows = flatten(recs)
    raw, ok = np.array([r["conf"] for r in rows]), np.array([r["km"] <= 25 for r in rows], float)
    p = out_of_fold(rows)
    new = relabel(rows, p)
    after = {k: [r for r in new if r["set"] == k] for k in recs}
    md = [f"Log loss over all {len(rows)} records: before {log_loss(raw, ok):.4f}, share only "
          f"{log_loss(out_of_fold(rows, False), ok):.4f}, share + masked fraction {log_loss(p, ok):.4f}.", ""]
    m = fit(rows)
    md += [f"Fitted on everything (calibration.py): share {m.coef_[0][0]:.3f}, masked {m.coef_[0][1]:.3f}, "
           f"intercept {m.intercept_[0]:.3f}", ""]
    md += tables(recs, "Before") + tables(after, "After")
    if args.check:
        md += check(Path(args.src), {r["author"] for r in rows})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "confidence.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
