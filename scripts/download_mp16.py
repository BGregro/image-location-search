"""Download what the MP16 photo lookup needs, resumably, with retries.

From Jia-py/G3-checkpoint (public, Apache-2.0): the FAISS index over 4.1M
MP16-Pro Flickr photos (g3.index, 38 GB), G3's image encoder (g3.pth, 1.8 GB),
the im2gps3k labels and G3's own neighbour ids for im2gps3k (used to check our
query vectors). From the gated Jia-py/MP16-Pro dataset: only the metadata CSV
that maps index rows to coordinates (needs `hf auth login` after accepting the
dataset's terms); the 400 GB of images are never downloaded.

    python scripts/download_mp16.py            # into ~/.cache/geolocate/g3

Files land directly in the target folder (local_dir), so there is no second
copy in the Hugging Face cache. An interrupted download resumes where it stopped.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from huggingface_hub import get_token, hf_hub_download

G3 = "Jia-py/G3-checkpoint"
MP16 = "Jia-py/MP16-Pro"
SMALL = ["im2gps3k_places365.csv", "I_g3_im2gps3k.npy", "config.json", "README.md"]
BIG = ["g3.pth", "g3.index"]
METADATA = ["metadata/MP16_Pro_filtered.csv"]


def default_dir() -> Path:
    base = os.environ.get("GEOLOCATE_CACHE") or Path.home() / ".cache" / "geolocate"
    return Path(base) / "g3"


def fetch(repo: str, name: str, out: Path, repo_type: str | None = None, tries: int = 8) -> bool:
    for attempt in range(tries):
        try:
            t0 = time.time()
            p = hf_hub_download(repo, name, repo_type=repo_type, local_dir=out)
            print(f"{time.strftime('%H:%M:%S')} ok {name} -> {p} ({time.time() - t0:.0f} s)", flush=True)
            return True
        except Exception as e:  # network errors, 5xx, gated access: retry, then give up on this file
            msg = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"{time.strftime('%H:%M:%S')} attempt {attempt + 1}/{tries} failed for {name}: {msg}", flush=True)
            if "401" in msg or "403" in msg or "GatedRepo" in msg:
                return False  # access problem: waiting won't help
            time.sleep(min(60 * 2**attempt, 900))
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=default_dir())
    ap.add_argument("--skip-big", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ok = all([fetch(G3, f, args.out) for f in SMALL])
    if get_token():
        ok &= all([fetch(MP16, f, args.out / "mp16", repo_type="dataset") for f in METADATA])
    else:
        print("no Hugging Face token: skipping the gated MP16-Pro metadata (run `hf auth login`, then this script again)", flush=True)
        ok = False
    if not args.skip_big:
        ok &= all([fetch(G3, f, args.out) for f in BIG])
    print("all done" if ok else "finished with files missing", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
