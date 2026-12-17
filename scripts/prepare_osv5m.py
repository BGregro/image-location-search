"""Download a random, reproducible sample of the OSV-5M test set.

OSV-5M (Astruc et al., CVPR 2024) is 5 million street-view photos with GPS,
from Mapillary. Its test set is 210K images in five ~2 GB zips on Hugging Face.
Instead of downloading 10 GB, we open the zips remotely and pull out only the
sampled photos (zip files allow reading one member via HTTP range requests).

Output:
    data/osv5m_sample/images/<id>.jpg
    data/osv5m_sample/labels.csv   (id, latitude, longitude, country, region, city)
"""

from __future__ import annotations

import argparse
import random
import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import HfFileSystem, hf_hub_download
from tqdm import tqdm

REPO = "osv5m/osv5m"
ZIPS = [f"images/test/{i:02d}.zip" for i in range(5)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=500, help="number of images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/osv5m_sample")
    ap.add_argument(
        "--exclude",
        default=None,
        help="labels.csv of another sample whose photos must not be reused (keeps a tuning set apart from the test set)",
    )
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(hf_hub_download(REPO, "test.csv", repo_type="dataset"), dtype={"id": str})
    labels = labels.set_index("id")

    fs = HfFileSystem()
    members = []  # (zip path, member name, id)
    for zp in ZIPS:
        with fs.open(f"datasets/{REPO}/{zp}", "rb") as f:
            for name in zipfile.ZipFile(f).namelist():
                if name.endswith(".jpg"):
                    members.append((zp, name, Path(name).stem))
    members = [m for m in members if m[2] in labels.index]
    if args.exclude:
        skip = set(pd.read_csv(args.exclude, dtype={"id": str})["id"])
        members = [m for m in members if m[2] not in skip]
    print(f"{len(members)} labelled test images available")

    rng = random.Random(args.seed)
    sample = sorted(rng.sample(members, args.n))

    by_zip: dict[str, list] = {}
    for zp, name, img_id in sample:
        by_zip.setdefault(zp, []).append((name, img_id))

    with tqdm(total=len(sample), desc="downloading") as bar:
        for zp, items in by_zip.items():
            with fs.open(f"datasets/{REPO}/{zp}", "rb", block_size=2**20) as f:
                z = zipfile.ZipFile(f)
                for name, img_id in items:
                    dest = out / "images" / f"{img_id}.jpg"
                    if not dest.exists():
                        dest.write_bytes(z.read(name))
                    bar.update()

    ids = [s[2] for s in sample]
    cols = ["latitude", "longitude", "country", "region", "city"]
    labels.loc[ids, cols].reset_index().to_csv(out / "labels.csv", index=False)
    print(f"Wrote {len(ids)} images and labels to {out}")


if __name__ == "__main__":
    main()
