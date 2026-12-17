"""Pick the reranking weights on a tuning sample (never on the test photos).

    python scripts/prepare_osv5m.py -n 500 --seed 1 --out data/osv5m_tune \\
        --exclude data/osv5m_sample/labels.csv
    python scripts/tune_rerank.py --data data/osv5m_tune --out results/country_rerank/tuning.json

Runs the models once per photo and caches the raw outputs, then tries every
weight combination in a grid, which takes seconds. Picks the combination with
the best average GeoGuessr score.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from geolocate.geo import geoguessr_score, haversine_km
from geolocate.rerank import RerankWeights, rerank

COUNTRY_WEIGHTS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5]
MASS_WEIGHTS = [0, 0.25, 0.5, 1, 2]
TOP_N = [5, 20, 100, 1000]


def cache_raw(data: Path, batch_size: int = 16) -> Path:
    """Run GeoCLIP, CLIP and StreetCLIP on every photo once; save raw outputs."""
    path = data / "raw_outputs.npz"
    if path.exists():
        return path
    from geolocate.country import CountryClassifier
    from geolocate.rerank import CountryRerankedLocator

    loc = CountryRerankedLocator("clip")
    street = CountryClassifier.streetclip(loc.country.codes, loc.geo.device)
    labels = pd.read_csv(data / "labels.csv", dtype={"id": str})
    idx, p, cp_clip, cp_street = [], [], [], []
    for s in tqdm(range(0, len(labels), batch_size), desc=f"models on {data.name}"):
        ims = [Image.open(data / "images" / f"{i}.jpg") for i in labels.id[s : s + batch_size]]
        a, b, c = loc.predict_raw(ims)
        idx.append(a), p.append(b), cp_clip.append(c)
        cp_street.append(street.predict(ims).cpu().numpy())
        for im in ims:
            im.close()
    np.savez_compressed(
        path,
        top_idx=np.concatenate(idx),
        top_p=np.concatenate(p),
        cp_clip=np.concatenate(cp_clip),
        cp_streetclip=np.concatenate(cp_street),
        codes=np.array(loc.country.codes),
        cc_idx=loc.cc_idx,
        gallery=loc.geo._gallery.cpu().numpy(),
    )
    return path


def score(raw, labels: pd.DataFrame, backbone: str, w: RerankWeights) -> dict:
    cp = raw[f"cp_{backbone}"]
    d, cc_hit = [], []
    for k, row in enumerate(labels.itertuples()):
        best = rerank(raw["top_idx"][k], raw["top_p"][k], cp[k], raw["cc_idx"], w)[0][0]
        lat, lon = raw["gallery"][best]
        d.append(haversine_km(row.latitude, row.longitude, lat, lon))
        cc_hit.append(raw["codes"][raw["cc_idx"][best]] == row.country)
    d = np.array(d)
    return {
        "geoguessr": float(np.mean([geoguessr_score(x) for x in d])),
        "median_km": float(np.median(d)),
        "country": float(np.mean(cc_hit)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/osv5m_tune")
    ap.add_argument("--out", default="results/country_rerank/tuning.json")
    args = ap.parse_args()

    data = Path(args.data)
    labels = pd.read_csv(data / "labels.csv", dtype={"id": str})
    raw = dict(np.load(cache_raw(data)))

    report = {"photos": len(labels)}
    # How good is each country classifier on its own?
    for b in ("clip", "streetclip"):
        top = raw["codes"][raw[f"cp_{b}"].argmax(1)]
        report[f"{b}_alone_country_acc"] = round(float(np.mean(top == labels.country.values)), 3)

    report["geoclip_only"] = score(raw, labels, "clip", RerankWeights(0, 0, 1000))
    for b in ("clip", "streetclip"):
        grid = []
        for cw, mw, n in itertools.product(COUNTRY_WEIGHTS, MASS_WEIGHTS, TOP_N):
            if cw == 0 and mw == 0:
                continue
            r = score(raw, labels, b, RerankWeights(cw, mw, n))
            grid.append({"country_weight": cw, "country_mass_weight": mw, "top_n": n, **r})
        grid.sort(key=lambda g: -g["geoguessr"])
        report[b] = {"best": grid[0], "top10": grid[:10]}
        print(f"\n{b}: best {grid[0]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, dict) or "best" not in v}, indent=2))


if __name__ == "__main__":
    main()
