"""Run the clue reader once per photo and save what it read.

    python scripts/cache_clues.py --data data/im2gps
    python scripts/cache_clues.py --data data/osv5m_sample

Appends one JSON line per photo to <data>/clues.jsonl and skips photos that
are already there, so a stopped run can simply be started again. Each line has
the clue text, the country probabilities after reading clues ("clues") and
when answering straight away ("direct"). ~20 s per photo on 4 CPU cores.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from geolocate.clues import DEFAULT_MODEL, ClueReader


def compact(p: dict[str, float]) -> dict[str, float]:
    return {c: round(v, 6) for c, v in sorted(p.items(), key=lambda kv: -kv[1]) if v >= 1e-6}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/osv5m_sample")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start", type=int, default=0, help="skip the first N photos (to run two copies in parallel)")
    args = ap.parse_args()

    data = Path(args.data)
    # Non-default models write to their own file, e.g. clues_Qwen3.5-4B.jsonl.
    out = data / ("clues.jsonl" if args.model == DEFAULT_MODEL else f"clues_{args.model.split('/')[-1]}.jsonl")
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines() if line.strip()}
    labels = pd.read_csv(data / "labels.csv", dtype={"id": str})
    if args.limit:
        labels = labels.head(args.limit)
    labels = labels.iloc[args.start :]
    todo = [i for i in labels.id if i not in done]
    if not todo:
        return
    reader = ClueReader(args.model)
    with out.open("a") as f:
        for i in tqdm(todo, desc=f"clues on {data.name}"):
            t = time.time()
            with Image.open(data / "images" / f"{i}.jpg") as im:
                reading, direct = reader.read(im, with_direct=True)
            rec = {
                "id": i,
                "model": args.model,
                "clues_text": reading.clues,
                "clues": compact(reading.country_p),
                "direct": compact(direct),
                "seconds": round(time.time() - t, 1),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
