"""Dated street photos with the real weather of their day, to train and test season.py.

    python scripts/prepare_season_set.py -n 2400       # ~30 min on a 4-core CPU, mostly CLIP

- Photos: OSV-5M test photos (they carry a capture time), the same number from every
  month, at most 3 per photographer. A quarter of the photographers are test only.
- Weather: ERA5 (Copernicus/ECMWF, public copy on Google Cloud, no account), as snow
  depth and 2 m temperature on the photo's day at its 0.25 degree cell.
- Climate: monthly mean temperature and share of days with snow per 1 degree cell,
  from two days a month in 2001-2020. Written to src/geolocate/climate.npz (small, shipped).

Output in data/season: labels.csv, features.npz (CLIP ViT-L/14 image features, the ones
GeoCLIP computes anyway). The photos themselves are not kept.
"""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

from geolocate.season import ClipFeatures

REPO = "osv5m/osv5m"
ZIP = "images/test/04.zip"  # the smallest of the five test archives, 453 MB

ERA5 = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"


def era5_field(variable: str, when: datetime, tries: int = 3) -> np.ndarray:
    """One hour of one ERA5 variable for the whole world, (721, 1440): 90N..90S, 0..360E."""
    from numcodecs import Blosc

    hour = int((when - datetime(1900, 1, 1)).total_seconds() // 3600)
    for k in range(tries):
        try:
            with urllib.request.urlopen(f"{ERA5}/{variable}/{hour}.0.0", timeout=60) as r:
                return np.frombuffer(Blosc().decode(r.read()), "<f4").reshape(721, 1440)
        except OSError:
            if k == tries - 1:
                raise


def build_climate(path: Path) -> None:
    days = [(y, m, d) for y in range(2001, 2021, 2) for m in range(1, 13) for d in (8, 22)]

    def one(ymd):
        t = (era5_field("2m_temperature", datetime(*ymd, 0)) + era5_field("2m_temperature", datetime(*ymd, 12))) / 2 - 273.15
        s = era5_field("snow_depth", datetime(*ymd, 12)) > 0.005  # 5 mm of water is ~3-5 cm of snow
        return ymd[1], t[::4, ::4], s[::4, ::4]  # 1 degree cells

    temp, snow, n = np.zeros((12, 181, 360)), np.zeros((12, 181, 360)), np.zeros(12)
    with ThreadPoolExecutor(12) as ex:
        for m, t, s in ex.map(one, days):
            temp[m - 1] += t
            snow[m - 1] += s
            n[m - 1] += 1
    n = n[:, None, None]
    np.savez_compressed(path, temp=np.round(temp / n).astype(np.int8), snow=np.round(100 * snow / n).astype(np.uint8))
    print(f"climate -> {path} ({path.stat().st_size / 1e3:.0f} kB)", flush=True)


def sample(n: int, seed: int) -> pd.DataFrame:
    d = pd.read_csv(hf_hub_download(REPO, "test.csv", repo_type="dataset"), dtype={"id": str}, low_memory=False)
    d["date"] = pd.to_datetime(d.captured_at, unit="ms")
    with zipfile.ZipFile(hf_hub_download(REPO, ZIP, repo_type="dataset")) as z:
        d = d[d.id.isin({Path(m).stem for m in z.namelist()})]
    d = d.sample(frac=1, random_state=seed)
    d = d[d.groupby("creator_id").cumcount() < 3]
    d = d[d.groupby(d.date.dt.month).cumcount() < n // 12].copy()
    rng = np.random.default_rng(seed)
    makers = d.creator_id.unique()
    test = set(rng.choice(makers, len(makers) // 4, replace=False))
    d["split"] = np.where(d.creator_id.isin(test), "test", "train")
    d["date"] = d.date.dt.strftime("%Y-%m-%d")
    return d[["id", "latitude", "longitude", "country", "date", "split"]].reset_index(drop=True)


def add_weather(d: pd.DataFrame) -> pd.DataFrame:
    def day(ymd):
        t0 = datetime.fromisoformat(ymd)
        rows = d.index[d.date == ymd]
        i = np.round((90 - d.latitude[rows]) * 4).astype(int).to_numpy()
        j = (np.round((d.longitude[rows] % 360) * 4).astype(int) % 1440).to_numpy()
        t = (era5_field("2m_temperature", t0) + era5_field("2m_temperature", t0.replace(hour=12))) / 2
        return rows, t[i, j] - 273.15, era5_field("snow_depth", t0.replace(hour=12))[i, j]

    with ThreadPoolExecutor(12) as ex:
        for rows, t, s in ex.map(day, sorted(d.date.unique())):
            d.loc[rows, "temp_c"], d.loc[rows, "snow_m"] = t, s
    return d


def add_features(d: pd.DataFrame, out: Path) -> None:
    clip, feats = ClipFeatures(normalise=False), []  # GeoCLIP needs the length too (eval_season.py)
    with zipfile.ZipFile(hf_hub_download(REPO, ZIP, repo_type="dataset")) as z:
        where = {Path(m).stem: m for m in z.namelist()}
        for k in range(0, len(d), 40):
            feats.append(clip([Image.open(io.BytesIO(z.read(where[i]))).convert("RGB") for i in d.id[k : k + 40]]))
            print(f"  {min(k + 40, len(d))}/{len(d)}", flush=True)
    np.savez(out / "features.npz", ids=d.id.to_numpy(str), x=np.concatenate(feats))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/season")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    climate = Path(__file__).parent.parent / "src/geolocate/climate.npz"
    if not climate.exists():
        build_climate(climate)
    if not (out / "labels.csv").exists():
        add_weather(sample(args.n, args.seed)).to_csv(out / "labels.csv", index=False)
    d = pd.read_csv(out / "labels.csv", dtype={"id": str})
    print(d.split.value_counts().to_dict(), "snow:", (d.snow_m > 0.005).mean().round(3), flush=True)
    if not (out / "features.npz").exists():
        add_features(d, out)


if __name__ == "__main__":
    main()
