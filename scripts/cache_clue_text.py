"""Clues, readable text and place names for photos, one JSON line per photo.

    python scripts/cache_clue_text.py check                       # 30 photos: one pass or two? (also takes --shard)
    python scripts/cache_clue_text.py run --shard 0/2 --threads 2 # two of these in parallel
    python scripts/cache_clue_text.py run --shard 1/2 --threads 2
    python scripts/cache_clue_text.py run --data data/im2gps --all --text-only
    python scripts/cache_clue_text.py stats

`run` takes 1,000 random outdoor photos of im2gps3k (prob_indoor < 0.5, seed 0;
--all takes every photo of --data) and appends to <data>/clue_text_<shard>.jsonl.
Photos already in any clue_text_*.jsonl are skipped, so a stopped run can be
started again. Each line: the country distribution, the clue lines, the text
the model transcribed, and the gazetteer place names found in it. The gazetteer
(reverse_geocoder's GeoNames cities1000 table) has coordinates but no
population; it only lists populated places (GeoNames feature class P).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from geolocate.clues import CLUE_PROMPT, CLUE_TEXT_PROMPT, ClueReader, split_transcript
from geolocate.doc_clues import fold, gazetteer, read_clues


def compact(p: dict) -> dict:
    return {c: round(v, 6) for c, v in sorted(p.items(), key=lambda kv: -kv[1]) if v >= 1e-6}


def read_lines(files) -> dict[str, dict]:
    """id -> record; a line cut off by a hard stop is ignored."""
    out = {}
    for f in files:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[r["id"]] = r
    return out


def cached(data: Path) -> dict[str, dict]:
    return read_lines(sorted(data.glob("clue_text_*.jsonl")))


def sample_ids(data: Path, n: int = 1000, seed: int = 0, everything: bool = False) -> list[str]:
    lab = pd.read_csv(data / "labels.csv", dtype={"id": str})
    if everything:
        return list(lab.id)
    ids = lab[lab.prob_indoor < 0.5].id.to_numpy()
    return list(np.random.default_rng(seed).choice(ids, min(n, len(ids)), replace=False))


def places(text: str) -> tuple[list[dict], dict]:
    c = read_clues(text)
    found = [{"name": n, "mentions": k, "feature_class": "P",
              "candidates": [[lat, lon, cc, adm] for lat, lon, cc, adm in gazetteer().get(fold(n), [])]}
             for n, k in c.places.items()]
    return found, dict(c.countries)


def record(reader: ClueReader, i: str, im, mode: str, text_only: bool = False) -> dict:
    t = time.time()
    rec = {"id": i, "mode": mode}
    if mode == "one":
        r = reader.read(im, prompt_text=CLUE_TEXT_PROMPT)
        text, clues = split_transcript(r.clues)
    else:
        r = None if text_only else reader.read(im, prompt_text=CLUE_PROMPT)
        clues = r.clues if r else None
        rec["seconds_clues"] = round(time.time() - t, 1)
        text = reader.transcribe(im)
    if r:
        rec["country_p"] = compact(r.country_p)
        rec["clues_text"] = clues
    rec["text"] = text
    rec["places"], rec["text_countries"] = places(text)
    rec["seconds"] = round(time.time() - t, 1)
    return rec


def check(data: Path, args) -> None:
    lab = pd.read_csv(data / "labels.csv", dtype={"id": str}).set_index("id")
    k, n = map(int, args.shard.split("/"))

    def records():
        return [json.loads(l) for p in sorted(data.glob("clue_check*.jsonl")) for l in p.read_text(encoding="utf-8").splitlines() if l]

    have = {(r["id"], r["mode"]) for r in records()}
    ids = [i for i in sample_ids(data)[: args.n][k::n] if not {(i, "one"), (i, "two")} <= have]
    reader = ClueReader(threads=args.threads, max_new_tokens=128) if ids else None
    with (data / f"clue_check_{k}of{n}.jsonl").open("a", encoding="utf-8") as f:
        for i in ids:
            for mode in ("two", "one"):
                if (i, mode) in have:
                    continue
                reader.max_new_tokens = 128 if mode == "two" else 192
                with Image.open(data / "images" / f"{i}.jpg") as im:
                    f.write(json.dumps(record(reader, i, im, mode), ensure_ascii=False) + "\n")
                f.flush()
    recs = records()
    for mode in ("two", "one"):
        rs = [r for r in recs if r["mode"] == mode]
        truth = [lab.country[r["id"]] for r in rs]
        top = [max(r["country_p"], key=r["country_p"].get) for r in rs]
        print(f"{mode} pass(es), {len(rs)} photos: country {np.mean([a == b for a, b in zip(top, truth)]):.0%}, "
              f"mean log p(true) {np.mean([np.log(r['country_p'].get(c, 0) + 1e-6) for r, c in zip(rs, truth)]):.2f}, "
              f"with text {sum(bool(r['text']) for r in rs)}, with a place {sum(bool(r['places']) for r in rs)}, "
              f"{np.mean([r['seconds'] for r in rs]):.0f} s/photo", flush=True)


def run(data: Path, args) -> None:
    k, n = map(int, args.shard.split("/"))
    done = set(cached(data))
    todo = [i for i in sample_ids(data, args.n, everything=args.all)[k::n] if i not in done]
    print(f"shard {k}/{n}: {len(todo)} photos to go", flush=True)
    if not todo:
        return
    reader = ClueReader(threads=args.threads, max_new_tokens=128 if args.mode == "two" else 192)
    t0 = time.time()
    path = data / f"clue_text_{k}of{n}.jsonl"
    if path.exists() and not path.read_bytes().endswith(b"\n"):
        with path.open("a", encoding="utf-8") as f:
            f.write("\n")  # the last run was cut off mid-line
    with path.open("a", encoding="utf-8") as f:
        for j, i in enumerate(todo, 1):
            with Image.open(data / "images" / f"{i}.jpg") as im:
                f.write(json.dumps(record(reader, i, im, args.mode, args.text_only), ensure_ascii=False) + "\n")
            f.flush()
            if j % 10 == 0 or j == len(todo):
                s = (time.time() - t0) / j
                print(f"{j}/{len(todo)}  {s:.1f} s/photo, ~{s * (len(todo) - j) / 60:.0f} min left", flush=True)


def stats(data: Path) -> None:
    rs = list(cached(data).values())
    if rs:
        print(f"{len(rs)} photos: text {sum(bool(r['text']) for r in rs)}, place name {sum(bool(r['places']) for r in rs)}, "
              f"country name {sum(bool(r['text_countries']) for r in rs)}, median {np.median([r['seconds'] for r in rs]):.1f} s/photo")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["check", "run", "stats"])
    ap.add_argument("--data", default="data/im2gps3k")
    ap.add_argument("--mode", choices=["one", "two"], default="two", help="text in the clue prompt, or a second pass")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--text-only", action="store_true", help="only the text pass (country answers are cached elsewhere)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    data = Path(args.data)
    if args.step == "check":
        args.n = args.n or 30
        check(data, args)
    elif args.step == "run":
        args.n = args.n or 1000
        run(data, args)
    else:
        stats(data)


if __name__ == "__main__":
    main()
