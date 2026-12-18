"""Download the Im2GPS test set: 237 everyday Flickr photos with GPS.

Im2GPS (Hays & Efros, CVPR 2008) is a classic benchmark of ordinary photos:
landmarks, cities, nature, people. It complements OSV-5M, which is all
street-level photos. Many papers report on it (GeoCLIP, PIGEON, ...).

The original host (graphics.cs.cmu.edu) isn't reachable from every network,
so this uses a Hugging Face mirror of the same zip, pinned to one commit, and
the ground-truth GPS from the GeoEstimation project (Müller-Budack et al.,
ECCV 2018) shipped in the same mirror.

Output:
    data/im2gps/images/<id>.jpg
    data/im2gps/labels.csv   (id, latitude, longitude, country)

The photos keep their Flickr owners' rights: use them for evaluation only and
don't commit them.
"""

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path

import reverse_geocoder as rg
from huggingface_hub import hf_hub_download

MIRROR = "niobures/GeoEstimation"
REVISION = "9c117322bab34b4457ef3597d58422f46bf84fb7"
IMAGES_ZIP = "datasets/IM2GPS/gps_query_imgs.zip"
LABELS_ZIP = "code/GeoEstimation.zip"
LABELS_CSV = "GeoEstimation/demo/data/scene_M_p_im2gps.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/im2gps")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(hf_hub_download(MIRROR, LABELS_ZIP, revision=REVISION)) as z:
        gt = {r["img_id"]: r for r in csv.DictReader(io.StringIO(z.read(LABELS_CSV).decode()))}

    rows = []
    with zipfile.ZipFile(hf_hub_download(MIRROR, IMAGES_ZIP, revision=REVISION)) as z:
        for name in z.namelist():
            if not name.lower().endswith(".jpg"):
                continue
            base = Path(name).name
            # Zip names add a "<place>_<number>_" prefix to the Flickr id used in the labels.
            key = next((k for k in gt if base.endswith(k)), None)
            if key is None:
                continue
            img_id = Path(key).stem
            (out / "images" / f"{img_id}.jpg").write_bytes(z.read(name))
            rows.append((img_id, float(gt[key]["gt_lat"]), float(gt[key]["gt_long"])))

    countries = rg.search([(lat, lon) for _, lat, lon in rows], mode=1, verbose=False)
    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "latitude", "longitude", "country"])
        for (img_id, lat, lon), c in zip(rows, countries):
            w.writerow([img_id, lat, lon, c["cc"]])
    print(f"{len(rows)} photos -> {out}")


if __name__ == "__main__":
    main()
