"""Download Im2GPS3k: 2,997 everyday Flickr photos with GPS (a 12x bigger Im2GPS).

Im2GPS3k (Vo, Jacobs & Hays, ICCV 2017) is the usual everyday-photo benchmark
next to Im2GPS (GeoCLIP, G3, PIGEON, ...). With 237 photos, Im2GPS results
carry about ±75 GeoGuessr points of noise; 2,997 photos cut that ~3.5x.

- Labels: im2gps3k_places365.csv from Jia-py/G3-checkpoint (Apache-2.0), with
  IMG_ID, LAT, LON and Places365 scene scores; `Prob_indoor` gives the
  outdoor subset (Prob_indoor < 0.5).
- Images: the standard im2gps3ktest.zip, linked from the G3 / GeoEstimation
  READMEs (a mediafire link). The download resumes after an error and is
  retried with waits in between.

Output:
    data/im2gps3k/images/<id>.jpg
    data/im2gps3k/labels.csv   (id, latitude, longitude, country, prob_indoor)

    python scripts/prepare_im2gps3k.py

The photos keep their Flickr owners' rights: use them for evaluation only and
don't commit them.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import time
import urllib.request
import zipfile
from pathlib import Path

import reverse_geocoder as rg
from huggingface_hub import hf_hub_download

LABELS_REPO = "Jia-py/G3-checkpoint"
LABELS_FILE = "im2gps3k_places365.csv"
PAGE = "https://www.mediafire.com/file/7ht7sn78q27o9we/im2gps3ktest.zip"
UA = {"User-Agent": "Mozilla/5.0"}
OUTDOOR_MAX_PROB_INDOOR = 0.5


def download_dir() -> Path:
    base = os.environ.get("GEOLOCATE_CACHE") or Path.home() / ".cache" / "geolocate"
    return Path(base) / "im2gps3k"


def direct_link() -> str:
    """mediafire's download links expire, so each attempt reads a fresh one from the page."""
    html = urllib.request.urlopen(urllib.request.Request(PAGE, headers=UA), timeout=60).read().decode("utf-8", "replace")
    links = re.findall(r'https?://download[^"\'\s<>]+im2gps3ktest\.zip', html)
    if not links:
        raise RuntimeError("no download link on the mediafire page")
    return links[0]


def download(dest: Path, tries: int = 8) -> Path:
    """Resumable download: an interrupted file continues with an HTTP Range request."""
    part = dest.with_suffix(".zip.part")
    for attempt in range(tries):
        try:
            url = direct_link()
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={have}-"} if have else UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:  # server ignored the range: start over
                    have = 0
                total = have + int(r.headers.get("Content-Length", 0))
                with part.open("ab" if have else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
            if total and part.stat().st_size < total:
                raise IOError(f"short download: {part.stat().st_size} of {total} bytes")
            with zipfile.ZipFile(part) as z:  # a complete file opens as a zip
                z.namelist()
            part.replace(dest)
            return dest
        except Exception as e:
            print(f"{time.strftime('%H:%M:%S')} download attempt {attempt + 1}/{tries} failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(min(30 * 2**attempt, 600))
    raise SystemExit("could not download im2gps3ktest.zip")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/im2gps3k")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    with open(hf_hub_download(LABELS_REPO, LABELS_FILE), newline="", encoding="utf-8") as f:
        gt = {r["IMG_ID"]: r for r in csv.DictReader(f)}

    dest = download_dir() / "im2gps3ktest.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        download(dest)

    rows = []
    with zipfile.ZipFile(dest) as z:
        for name in z.namelist():
            base = Path(name).name  # bare file name only: nothing is written outside images/
            if base not in gt or not base.lower().endswith(".jpg"):
                continue
            img_id = Path(base).stem
            target = out / "images" / f"{img_id}.jpg"
            if not target.exists():
                target.write_bytes(z.read(name))
            r = gt[base]
            rows.append((img_id, float(r["LAT"]), float(r["LON"]), float(r["Prob_indoor"])))

    missing = len(gt) - len(rows)
    countries = rg.search([(lat, lon) for _, lat, lon, _ in rows], mode=1, verbose=False)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "latitude", "longitude", "country", "prob_indoor"])
        for (img_id, lat, lon, pin), c in zip(rows, countries):
            w.writerow([img_id, lat, lon, c["cc"], round(pin, 4)])
    outdoor = sum(pin < OUTDOOR_MAX_PROB_INDOOR for *_, pin in rows)
    print(f"{len(rows)} photos -> {out} ({outdoor} outdoor, Prob_indoor < {OUTDOOR_MAX_PROB_INDOOR}); {missing} labels without an image")


if __name__ == "__main__":
    main()
