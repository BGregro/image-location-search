"""Build a test set of everyday photos with people: im2gps3k photos after person masking.

Runs the collection tool's PersonMasker (masking.py, unchanged) on every
im2gps3k photo and keeps those where at least --min-fraction of the image is
masked. For each kept photo it saves the masked copy and the boolean mask:

    data/im2gps3k_people/masked/<id>.jpg   people filled with solid grey
    data/im2gps3k_people/masks/<id>.png    the grey area (1 bit, image size)
    data/im2gps3k_people/scan.jsonl        id, people, masked fraction (every photo)
    data/im2gps3k_people/labels.csv        the selected photos (<= --cap, random, seed 0)

The fill variants in scripts/eval_mask_fill.py start from masked/ + masks/,
never from the unmasked photo (only the "original" upper-bound row reads it).

Resumable: every photo is appended to scan.jsonl as soon as it is done and
skipped on a re-run.

    python scripts/prepare_people_set.py
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from geolocate.masking import PersonMasker, apply_mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/im2gps3k"))
    ap.add_argument("--out", type=Path, default=Path("data/im2gps3k_people"))
    ap.add_argument("--min-fraction", type=float, default=0.03)
    ap.add_argument("--cap", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = args.out
    (out / "masked").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    with open(args.src / "labels.csv", newline="", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    scan_path = out / "scan.jsonl"
    done = set()
    if scan_path.exists():
        done = {json.loads(line)["id"] for line in scan_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [r for r in labels if r["id"] not in done]
    print(f"{len(done)} of {len(labels)} photos already scanned", flush=True)
    if todo:
        masker = PersonMasker()
        t0 = time.time()
        with open(scan_path, "a", encoding="utf-8") as scan:
            for n, r in enumerate(todo, 1):
                with Image.open(args.src / "images" / f"{r['id']}.jpg") as im:
                    im = im.convert("RGB")
                mask, people = masker.person_mask(im)
                frac = float(mask.mean())
                if frac >= args.min_fraction:
                    full = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(im.size, Image.NEAREST)) > 0
                    apply_mask(im, mask).save(out / "masked" / f"{r['id']}.jpg", quality=95)
                    Image.fromarray(full).save(out / "masks" / f"{r['id']}.png")
                scan.write(json.dumps({"id": r["id"], "people": people, "fraction": round(frac, 5)}) + "\n")
                scan.flush()
                if n % 50 == 0 or n == len(todo):
                    secs = (time.time() - t0) / n
                    print(f"{len(done) + n}/{len(labels)} scanned, {secs:.1f} s/photo, ~{secs * (len(todo) - n) / 60:.0f} min left", flush=True)

    rows = [json.loads(line) for line in scan_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    frac = np.array([r["fraction"] for r in rows])
    people = np.array([r["people"] for r in rows])
    kept = [r for r in rows if r["fraction"] >= args.min_fraction]
    rng = np.random.default_rng(args.seed)
    pick = sorted(rng.choice(len(kept), size=min(args.cap, len(kept)), replace=False))
    chosen = {kept[i]["id"] for i in pick}
    by_id = {r["id"]: r for r in labels}
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "latitude", "longitude", "country", "people", "fraction"])
        for r in kept:
            if r["id"] in chosen:
                b = by_id[r["id"]]
                w.writerow([r["id"], b["latitude"], b["longitude"], b["country"], r["people"], r["fraction"]])
    stats = {
        "scanned": len(rows),
        "with_people": int((people > 0).sum()),
        "masked_ge_min": len(kept),
        "selected": len(chosen),
        "fraction_quantiles_of_kept": {q: round(float(np.quantile(frac[frac >= args.min_fraction], q)), 3)
                                       for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(kept) else {},
        "kept_by_band": {b: int(((frac >= lo) & (frac < hi)).sum()) for b, (lo, hi) in
                         {"3-10%": (0.03, 0.10), "10-25%": (0.10, 0.25), ">25%": (0.25, 1.01)}.items()},
    }
    (out / "scan_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
