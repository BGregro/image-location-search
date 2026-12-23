"""Frozen split and scoring for the improvement loop (results/loop/). Do not edit after round 0.

    python scripts/loop_score.py split                       # results/loop/split.json (once)
    python scripts/loop_score.py compare NEW BEST            # preds files data/loop/preds/<name>.npz

DEV / LOCKED: im2gps3k photos with prob_indoor < 0.5, split by photographer (seed 0),
photographers added in random order until DEV holds 70% of the photos. LOCKED is scored once,
at the end (scripts/loop_locked.py); nothing here returns its labels.

A preds file holds (n, 2) lat/lon arrays: dev0, dev1 (out of fold, fold seeds 0 and 1, in
dev_ids() order) and the guards osv, im2gps (model fitted on all of DEV).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "results/loop/split.json"
PREDS = ROOT / "data/loop/preds"
SETS = {"dev": "im2gps3k", "osv": "osv5m_sample", "im2gps": "im2gps"}
FOLDS = 5


def author(i: str) -> str:
    return i.rsplit("_", 1)[1]


def make_split() -> dict:
    lab = pd.read_csv(ROOT / "data/im2gps3k/labels.csv", dtype={"id": str})
    ids = sorted(lab.id[lab.prob_indoor < 0.5])
    names = np.random.default_rng(0).permutation(sorted({author(i) for i in ids}))
    counts = pd.Series([author(i) for i in ids]).value_counts()
    dev, n = set(), 0
    for a in names:
        if n >= 0.7 * len(ids):
            break
        dev.add(a)
        n += int(counts[a])
    return {"seed": 0, "dev": [i for i in ids if author(i) in dev], "locked": [i for i in ids if author(i) not in dev]}


def dev_ids() -> list[str]:
    return json.loads(SPLIT.read_text())["dev"]


def labels(name: str) -> pd.DataFrame:
    """Truth of 'dev', 'osv' or 'im2gps' (never LOCKED)."""
    lab = pd.read_csv(ROOT / "data" / SETS[name] / "labels.csv", dtype={"id": str})
    if name == "dev":
        lab = lab.set_index("id").loc[dev_ids()].reset_index()
    return lab


def folds(ids, seed: int, k: int = FOLDS) -> np.ndarray:
    """Fold per photo; a photographer's photos stay together, folds of similar size."""
    a = np.array([author(i) for i in ids])
    names, counts = np.unique(a, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(names))
    order = order[np.argsort(-counts[order] // 10, kind="stable")]  # large ones first, random within similar size
    size, fold = np.zeros(k), {}
    for j in order:
        f = int(np.argmin(size))
        fold[names[j]] = f
        size[f] += counts[j]
    return np.array([fold[x] for x in a])


def km(p, q) -> np.ndarray:
    p, q = np.radians(np.asarray(p, float)), np.radians(np.asarray(q, float))
    h = np.sin((q[:, 0] - p[:, 0]) / 2) ** 2 + np.cos(p[:, 0]) * np.cos(q[:, 0]) * np.sin((q[:, 1] - p[:, 1]) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def points(d) -> np.ndarray:
    """GeoGuessr score per photo, the same formula as geolocate.geo.geoguessr_score."""
    from geolocate.geo import geoguessr_score

    return np.array([geoguessr_score(float(x)) for x in d])


def boot(g, clusters=None, n: int = 10000, seed: int = 1) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    if clusters is None:
        m = np.concatenate([rng.choice(g, (500, len(g))).mean(1) for _ in range(n // 500)])
    else:
        _, inv = np.unique(clusters, return_inverse=True)
        s, c = np.bincount(inv, g), np.bincount(inv)
        pick = rng.integers(0, len(s), (n, len(s)))
        m = s[pick].sum(1) / c[pick].sum(1)
    return tuple(float(x) for x in np.percentile(m, [2.5, 97.5]))


def compare(new: str, best: str, verbose: bool = True) -> dict:
    a, b = np.load(PREDS / f"{new}.npz"), np.load(PREDS / f"{best}.npz")
    out = {}
    for key, name in (("dev0", "dev"), ("dev1", "dev"), ("osv", "osv"), ("im2gps", "im2gps")):
        lab = labels(name)
        t = lab[["latitude", "longitude"]].to_numpy(float)
        da, db = km(a[key], t), km(b[key], t)
        sa, sb = points(da), points(db)
        cl = [author(i) for i in lab.id] if name != "osv" else None
        r = {"score": sa.mean(), "best": sb.mean(), "gain": (sa - sb).mean(), "ci": boot(sa - sb), "ci_author": boot(sa - sb, cl),
             "w25": (da <= 25).mean(), "w25_best": (db <= 25).mean(), "median": float(np.median(da))}
        out[key] = r
        if verbose:
            print(f"{key:7} {r['score']:7.1f} vs {r['best']:7.1f}  gain {r['gain']:+6.1f} ({r['ci'][0]:+.1f} to {r['ci'][1]:+.1f}; "
                  f"by photographer {r['ci_author'][0]:+.1f} to {r['ci_author'][1]:+.1f})  <=25 km {r['w25']:.1%} vs {r['w25_best']:.1%}  median {r['median']:.0f} km")
    ok = {"dev": out["dev0"]["ci"][0] > 0, "second seed": out["dev1"]["gain"] > 0,
          "guards": all(out[k]["ci"][1] >= 0 for k in ("osv", "im2gps"))}
    out["keep"] = all(ok.values())
    if verbose:
        print(ok, "KEEP" if out["keep"] else "DROP")
    return out


if __name__ == "__main__":
    if sys.argv[1] == "split":
        if SPLIT.exists():
            sys.exit("split.json exists already; it is never remade")
        s = make_split()
        SPLIT.write_text(json.dumps(s))
        print(f"DEV {len(s['dev'])} photos, {len({author(i) for i in s['dev']})} photographers; "
              f"LOCKED {len(s['locked'])} photos, {len({author(i) for i in s['locked']})} photographers")
    else:
        compare(sys.argv[2], sys.argv[3])
