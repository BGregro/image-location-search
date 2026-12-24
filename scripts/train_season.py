"""Train season.py's two linear models and check them on other photographers' photos.

    python scripts/prepare_season_set.py
    python scripts/train_season.py --data data/season --out results/season

The check: for each test photo, does its real date fit better than a random date at the
same place (season.fit > the random date's fit)? 50% is guessing. Reported with the
usual climate of the month, and with the measured weather of the day.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_predict

from geolocate.season import HERE, SNOW_M, SeasonReader, climate


def outdoor_direction() -> np.ndarray:
    """CLIP text features: outdoors minus indoors."""
    import torch
    from transformers import CLIPModel, CLIPTokenizerFast

    name = "openai/clip-vit-large-patch14"
    model, tok = CLIPModel.from_pretrained(name).eval(), CLIPTokenizerFast.from_pretrained(name)

    def embed(texts):
        with torch.no_grad():
            f = model.get_text_features(**tok(texts, return_tensors="pt", padding=True))
        f = f if isinstance(f, torch.Tensor) else f.pooler_output
        f = (f / f.norm(dim=-1, keepdim=True)).mean(0)
        return (f / f.norm()).numpy()

    return embed(["a photo taken outdoors", "an outdoor photo of a garden, street or landscape", "a photo of a building from outside"]) \
        - embed(["a photo taken indoors", "an indoor photo of a room", "a close-up photo of an object or a floor"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/season")
    ap.add_argument("--out", default="results/season")
    args = ap.parse_args()
    d = pd.read_csv(Path(args.data) / "labels.csv", dtype={"id": str})
    z = np.load(Path(args.data) / "features.npz")
    assert (z["ids"] == d.id.to_numpy(str)).all()
    x = z["x"].astype(float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    tr = (d.split == "train").to_numpy()
    temp, snow = d.temp_c.to_numpy(), (d.snow_m.fillna(0) > SNOW_M).to_numpy()

    ridge = RidgeCV(np.logspace(-3, 2, 16)).fit(x[tr], temp[tr])
    oof = cross_val_predict(ridge, x[tr], temp[tr], cv=GroupKFold(5), groups=np.arange(tr.sum()) // 3)
    logit = LogisticRegressionCV(Cs=np.logspace(-1, 3, 9), cv=5, scoring="neg_log_loss", max_iter=3000).fit(x[tr], snow[tr])
    p = snow[tr].mean()
    np.savez(HERE / "season.npz", temp_w=ridge.coef_.astype(np.float32), temp_b=ridge.intercept_,
             temp_sd=(oof - temp[tr]).std(), prior_temp=temp[tr].mean(), prior_sd=temp[tr].std(),
             snow_w=logit.coef_[0].astype(np.float32), snow_b=logit.intercept_[0], snow_prior=np.log(p / (1 - p)),
             outdoor_w=outdoor_direction().astype(np.float32))

    reader, rng, te = SeasonReader(), np.random.default_rng(0), np.flatnonzero(~tr)
    pred = x[te] @ ridge.coef_ + ridge.intercept_
    ps = logit.predict_proba(x[te])[:, 1]
    rows = []
    for n in te:
        lat, lon, day = d.latitude[n], d.longitude[n], date.fromisoformat(d.date[n])
        r = reader(x[n])
        other = [day.replace(month=1, day=1) + timedelta(days=int(k)) for k in rng.integers(0, 365, 20)]
        fits = np.array([r.fit(lat, lon, [o]) for o in other])
        swing = np.ptp(climate().at(lat, lon)[0])
        real, weather = r.fit(lat, lon, [day]), r.fit(lat, lon, [day], np.array([temp[n]]), np.array([float(snow[n])]))
        rows.append((swing, real, weather, np.mean((real > fits) + 0.5 * (real == fits)),
                     np.mean((weather > fits) + 0.5 * (weather == fits)), np.log(real), np.log(weather), np.log(fits).mean()))
    a = np.array(rows)
    out = {"train": int(tr.sum()), "test": len(te), "temp_mae_c": float(np.abs(pred - temp[te]).mean()),
           "temp_r": float(np.corrcoef(pred, temp[te])[0, 1]),
           "street_photos_called_outdoors": float(reader.outdoors(x[te]).mean()), "snow_photos": int(snow[te].sum()), "snow_found": float((ps[snow[te]] > 0.5).mean()),
           "snow_false": float((ps[~snow[te]] > 0.5).mean())}
    for name, m in {"all places": a[:, 0] > -1, "strong seasons (>15 C swing)": a[:, 0] > 15, "weak seasons (<=8 C swing)": a[:, 0] <= 8}.items():
        out[name] = {"photos": int(m.sum()), "climate_beats_random_date": float(a[m, 3].mean()),
                     "weather_beats_random_date": float(a[m, 4].mean()),
                     "typical_factor_real_date": float(np.exp(a[m, 5].mean())),
                     "typical_factor_real_weather": float(np.exp(a[m, 6].mean())),
                     "typical_factor_random_date": float(np.exp(a[m, 7].mean()))}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
