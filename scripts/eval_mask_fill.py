"""Which way of feeding a person-masked photo to the geolocator works best?

Test set: data/im2gps3k_people (scripts/prepare_people_set.py), im2gps3k photos
where >= 3% of the image is masked. Every variant starts from the masked copy
(mask_fill.py), except "original", the unmasked photo, which is only the upper bound.

    python scripts/eval_mask_fill.py predict            # slow (all variants, auto + mp16), resumable
                                                        # ("crop" needs no run: it is the first view of "crops")
    python scripts/eval_mask_fill.py report --out results/mask_fill

predict: for each variant and photo, auto's and mp16's top-5 guesses per view
are appended to <data>/preds/<variant>.jsonl (one line per photo, skipped on a
re-run). One MP16Locator call gives both: auto's guesses are its first stage.

report: one guess per photo and method. A variant with several views (crops)
scores each candidate by the area-weighted sum over views of the best guess
probability within 25 km. With one view this is simply the top guess. It reports
GeoGuessr average, median km, <=1/25/200/750 km, country and the East Africa
pull, with paired 95% bootstrap ranges of the difference to "grey", overall and
by masked fraction.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from geolocate.geo import geoguessr_score, haversine_km

VARIANTS = ("original", "grey", "mean", "telea", "ns", "lama", "crop", "crops")
PREDICTED = ("grey", "crops", "telea", "mean", "original", "ns", "lama")  # "crop" is the largest view of "crops"
NAIROBI = (-1.286, 36.817)
EAST_AFRICA = {"KE", "TZ", "UG", "RW", "BI", "ET", "SO", "SS", "DJ", "ER"}
THRESHOLDS = (1, 25, 200, 750)
BANDS = {"3-10%": (0.03, 0.10), "10-25%": (0.10, 0.25), ">25%": (0.25, 1.01)}


def read_labels(data: Path) -> list[dict]:
    with open(data / "labels.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def done_ids(path: Path) -> set:
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def load_views(data: Path, src: Path, pid: str, variant: str):
    from PIL import Image

    from geolocate.mask_fill import fill_views

    if variant == "original":
        with Image.open(src / "images" / f"{pid}.jpg") as im:
            return [(im.convert("RGB"), 1.0)]
    with Image.open(data / "masked" / f"{pid}.jpg") as im:
        masked = im.convert("RGB")
    mask = np.asarray(Image.open(data / "masks" / f"{pid}.png")) > 0
    return fill_views(masked, variant, mask)


def predict(args) -> None:
    from geolocate.mp16 import MP16Locator

    data, src = Path(args.data), Path(args.src)
    labels = read_labels(data)
    (data / "preds").mkdir(exist_ok=True)
    loc = MP16Locator()
    auto_predict = loc.auto.predict
    captured = {}

    def capture(images, top_k=5):  # keep auto's own guesses (mp16's first stage)
        captured["base"] = auto_predict(images, top_k)
        return captured["base"]

    loc.auto.predict = capture
    for variant in [v for v in args.variants if v != "crop"]:
        path = data / "preds" / f"{variant}.jsonl"
        have = done_ids(path)
        todo = [r["id"] for r in labels if r["id"] not in have]
        print(f"{variant}: {len(have)} done, {len(todo)} to go", flush=True)
        t0 = time.time()
        with open(path, "a", encoding="utf-8") as f:
            for s in range(0, len(todo), args.batch):
                ids = todo[s : s + args.batch]
                views, weights, owner = [], [], []
                for n, pid in enumerate(ids):
                    for v, w in load_views(data, src, pid, variant):
                        views.append(v)
                        weights.append(w)
                        owner.append(n)
                mp = loc.predict(views, 5)
                base = captured["base"]
                for n, pid in enumerate(ids):
                    rec = {"id": pid, "views": []}
                    for k in [k for k, o in enumerate(owner) if o == n]:
                        rec["views"].append({
                            "w": round(weights[k], 4),
                            "auto": [[round(g.lat, 4), round(g.lon, 4), round(g.prob, 5)] for g in base[k][:5]],
                            "mp16": [[round(g.lat, 4), round(g.lon, 4), round(g.prob, 5)] for g in mp[k][:5]]})
                    f.write(json.dumps(rec) + "\n")
                f.flush()
                n_done = s + len(ids)
                secs = (time.time() - t0) / n_done
                print(f"  {variant} {len(have) + n_done}/{len(labels)}  {secs:.1f} s/photo, "
                      f"~{secs * (len(todo) - n_done) / 60:.0f} min left", flush=True)


def pick(views: list[dict], method: str, radius_km: float = 25.0) -> tuple[float, float]:
    """One guess from one or more views (see module docstring)."""
    if len(views) == 1:
        lat, lon, _ = views[0][method][0]
        return lat, lon
    cands = [(g[0], g[1]) for v in views for g in v[method]]
    best, best_s = cands[0], -1.0
    for c in cands:
        sc = sum(v["w"] * max([g[2] for g in v[method] if haversine_km(c[0], c[1], g[0], g[1]) <= radius_km], default=0.0)
                 for v in views)
        if sc > best_s:
            best, best_s = c, sc
    return best


def per_photo(data: Path, variant: str, method: str, labels: dict) -> dict:
    """id -> (error km, GeoGuessr points, predicted country, number of views)."""
    import reverse_geocoder as rg

    src = "crops" if variant == "crop" else variant
    recs = [json.loads(line) for line in (data / "preds" / f"{src}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    recs = [r for r in recs if r["id"] in labels]
    if variant == "crop":  # the largest person-free crop alone (views are sorted by area)
        recs = [{**r, "views": r["views"][:1]} for r in recs]
    guesses = [pick(r["views"], method) for r in recs]
    ccs = [h["cc"] for h in rg.search(guesses, mode=1, verbose=False)] if guesses else []
    out = {}
    for r, g, cc in zip(recs, guesses, ccs):
        lab = labels[r["id"]]
        e = haversine_km(g[0], g[1], float(lab["latitude"]), float(lab["longitude"]))
        out[r["id"]] = {"km": e, "pts": geoguessr_score(e), "cc": cc, "true_cc": lab["country"],
                        "nairobi": haversine_km(g[0], g[1], *NAIROBI) <= 200, "views": len(r["views"])}
    return out


METRICS = {
    "GeoGuessr": lambda p: p["pts"],
    **{f"≤{t} km": (lambda t: lambda p: float(p["km"] <= t))(t) for t in THRESHOLDS},
    "country": lambda p: float(p["cc"] == p["true_cc"]),
    "East Africa": lambda p: float(p["cc"] in EAST_AFRICA),
    "Nairobi ±200 km": lambda p: float(p["nairobi"]),
}


def diff_range(a: np.ndarray, b: np.ndarray, seed: int = 1, n: int = 2000) -> tuple[float, float, float]:
    """Mean of a - b and its paired 95% bootstrap range."""
    d = a - b
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def table(res: dict, ids: list[str], method: str) -> list[str]:
    """Markdown rows for one method over the photo ids."""
    rows = ["| variant | GeoGuessr (Δ vs grey, 95% range) | median km | ≤1 km | ≤25 km | ≤200 km | ≤750 km | country | East Africa | Nairobi ±200 km | gap to original recovered |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    g = res["grey"][method]
    o = res["original"][method]
    g_pts = np.array([g[i]["pts"] for i in ids], float)
    o_pts = np.array([o[i]["pts"] for i in ids], float)
    for v in VARIANTS:
        r = res[v][method]
        pts = np.array([r[i]["pts"] for i in ids], float)
        cells = [f"{pts.mean():,.0f}"]
        if v != "grey":
            d, lo, hi = diff_range(pts, g_pts)
            cells[0] += f" ({d:+.0f}, {lo:+.0f} to {hi:+.0f})"
        cells.append(f"{np.median([r[i]['km'] for i in ids]):,.0f}")
        for name in ("≤1 km", "≤25 km", "≤200 km", "≤750 km", "country", "East Africa", "Nairobi ±200 km"):
            vals = np.array([METRICS[name](r[i]) for i in ids])
            c = f"{vals.mean():.1%}"
            if v != "grey" and name in ("≤25 km", "≤750 km", "country", "East Africa"):
                gv = np.array([METRICS[name](g[i]) for i in ids])
                d, lo, hi = diff_range(vals, gv)
                c += f" ({100 * d:+.1f}, {100 * lo:+.1f} to {100 * hi:+.1f})"
            cells.append(c)
        gap = o_pts.mean() - g_pts.mean()
        cells.append("–" if v in ("grey", "original") or abs(gap) < 1 else f"{(pts.mean() - g_pts.mean()) / gap:.0%}")
        rows.append(f"| {v} | " + " | ".join(cells) + " |")
    return rows


def report(args) -> None:
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = {r["id"]: r for r in read_labels(data)}
    res = {v: {m: per_photo(data, v, m, labels) for m in ("auto", "mp16")} for v in VARIANTS}
    ids = sorted(set.intersection(*[set(res[v][m]) for v in VARIANTS for m in ("auto", "mp16")]))
    frac = {i: float(labels[i]["fraction"]) for i in ids}
    lines = [f"Photos scored with every variant: {len(ids)}", ""]
    summary = {"photos": len(ids), "methods": {}}
    for m in ("auto", "mp16"):
        lines += [f"## {m}, all photos", ""] + table(res, ids, m) + [""]
        for band, (lo, hi) in BANDS.items():
            sub = [i for i in ids if lo <= frac[i] < hi]
            if len(sub) >= 20:
                lines += [f"### {m}, masked {band} ({len(sub)} photos)", ""] + table(res, sub, m) + [""]
        summary["methods"][m] = {v: {k: float(np.mean([f(res[v][m][i]) for i in ids])) for k, f in METRICS.items()}
                                 for v in VARIANTS}
    views = [res["crops"]["auto"][i]["views"] for i in ids]
    lines += [f"crops: views per photo {np.bincount(views).tolist()} (index = number of views)"]
    (out / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    with open(out / "per_photo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "fraction", "method", "variant", "km", "points", "country", "true_country"])
        for m in ("auto", "mp16"):
            for v in VARIANTS:
                for i in ids:
                    p = res[v][m][i]
                    w.writerow([i, frac[i], m, v, round(p["km"], 1), p["pts"], p["cc"], p["true_cc"]])
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["predict", "report"])
    ap.add_argument("--data", default="data/im2gps3k_people")
    ap.add_argument("--src", default="data/im2gps3k")
    ap.add_argument("--variants", nargs="+", default=list(PREDICTED), choices=VARIANTS)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="results/mask_fill")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    predict(args) if args.step == "predict" else report(args)


if __name__ == "__main__":
    main()
