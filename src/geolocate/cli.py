"""Command line: `geolocate photo.jpg [more.jpg ...]`."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from . import DEFAULT_METHOD, METHODS, locate
from .geo import country_name


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Guess where a photo was taken.")
    ap.add_argument("images", nargs="+", help="image files")
    ap.add_argument("-k", "--top-k", type=int, default=5, help="number of guesses to show")
    ap.add_argument("--ignore-exif", action="store_true", help="skip GPS metadata, always use the model")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    ap.add_argument(
        "--method",
        choices=METHODS,
        default=DEFAULT_METHOD,
        help=f"model: auto (picks per photo), clues (auto + reads GeoGuessr-style clues with a local AI, slower), zoom (auto + compares nearby Mapillary street photos; needs MAPILLARY_TOKEN and sends the guessed coordinates, never the photo, to Mapillary), mp16 (auto + lookup among 4.1M Flickr photos with G3's index; needs scripts/download_mp16.py, ~1.5 min on CPU), retrieval (street-photo lookup), geoclip (baseline), clip or streetclip country reranking (default {DEFAULT_METHOD})",
    )
    args = ap.parse_args(argv)

    for path in args.images:
        loc = locate(path, top_k=args.top_k, use_exif=not args.ignore_exif, method=args.method)
        if args.json:
            d = asdict(loc)
            d["place"] = str(loc.place) if loc.place else None
            d["map_url"] = loc.map_url
            d["image"] = path
            print(json.dumps(d, ensure_ascii=False))
            continue
        print(f"\n{path}")
        how = "from photo GPS metadata" if loc.source == "exif" else f"model guess, confidence {loc.confidence:.1%}"
        print(f"  {loc.lat:.5f}, {loc.lon:.5f}  ({how})")
        if loc.place:
            print(f"  Near: {loc.place}")
        print(f"  Map:  {loc.map_url}")
        if loc.clues:
            print("  Clues the AI read:")
            for line in loc.clues.splitlines():
                print(f"    {line.strip()}")
            top = ", ".join(f"{country_name(c)} {p:.0%}" for c, p in loc.clue_countries[:3])
            print(f"  Countries the clues point to: {top}")
        if loc.alternatives:
            print("  Other guesses:")
            for i, a in enumerate(loc.alternatives, 2):
                print(f"    {i}. {a['lat']:.4f}, {a['lon']:.4f}  {a['prob']:.1%}  {a.get('place', '')}")


if __name__ == "__main__":
    main()
