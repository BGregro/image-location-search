"""Guess where a photo was taken: EXIF GPS first, then an AI model."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .exif import read_gps
from .geo import Place, map_link, reverse_geocode

__all__ = ["Location", "locate"]


@dataclass
class Location:
    lat: float
    lon: float
    source: str  # "exif", or the model method that made the guess
    confidence: float | None  # model probability of the top guess; None for EXIF
    place: Place | None = None
    alternatives: list[dict] = field(default_factory=list)
    clues: str | None = None  # what the clue reader saw (method "clues" only)
    clue_countries: list[tuple[str, float]] = field(default_factory=list)  # its top countries

    @property
    def map_url(self) -> str:
        return map_link(self.lat, self.lon)


# "auto": per photo, use "retrieval" for street-level photos and "streetclip"
#   for everyday photos (see router.py). Best overall.
# "retrieval": look up the most similar of 4.9M street photos with known
#   positions (Chipoint v2 gallery, see retrieval.py). Best by far.
# "clues": "auto", plus a local vision-language model that reads GeoGuessr-style
#   clues (text, signs, road lines, poles, plants...) into a country prior that
#   reorders the guesses (see clues.py). Slower (~25 s/photo on CPU).
# "zoom": "auto", then fetch Mapillary street photos around each top guess and
#   rerank the guesses by how much their surroundings look like the photo (see
#   zoom.py). Needs MAPILLARY_TOKEN; sends guessed coordinates, never the photo.
# "mp16": "auto", plus a lookup among 4.1M geotagged Flickr photos (G3's MP16
#   index, see mp16.py) that moves everyday photos' guesses. Needs ~40 GB of
#   downloads and the gated MP16-Pro metadata; ~1.5 min per call on CPU.
# "geoclip": GeoCLIP alone (the baseline).
# "clip" / "streetclip": GeoCLIP reranked by a zero-shot country classifier
#   (see rerank.py). Results for each are in results/.
METHODS = ("auto", "clues", "zoom", "mp16", "retrieval", "geoclip", "clip", "streetclip")
DEFAULT_METHOD = "auto"

_locators: dict = {}


def _get_locator(method: str):
    if method not in _locators:
        if method == "auto":
            from .router import AutoLocator

            _locators[method] = AutoLocator()
        elif method == "clues":
            from .router import AutoLocator

            _locators[method] = AutoLocator(clues=True)
        elif method == "zoom":
            from .zoom import ZoomLocator

            _locators[method] = ZoomLocator()
        elif method == "mp16":
            from .mp16 import MP16Locator

            _locators[method] = MP16Locator()
        elif method == "retrieval":
            from .retrieval import RetrievalLocator

            _locators[method] = RetrievalLocator()
        elif method == "geoclip":
            from .model import GeoCLIPLocator

            _locators[method] = GeoCLIPLocator()
        else:
            from .rerank import CountryRerankedLocator

            _locators[method] = CountryRerankedLocator(method)
    return _locators[method]


def locate(
    path: str | Path,
    top_k: int = 5,
    use_exif: bool = True,
    geocode: bool = True,
    method: str = DEFAULT_METHOD,
) -> Location:
    """Best guess of where the photo at `path` was taken."""
    if use_exif and (gps := read_gps(path)):
        loc = Location(gps[0], gps[1], source="exif", confidence=None)
    else:
        locator = _get_locator(method)
        guesses = locator.predict_path(path, top_k=top_k)
        best = guesses[0]
        loc = Location(
            best.lat,
            best.lon,
            source=best.method or method,
            confidence=best.prob,
            alternatives=[{"lat": g.lat, "lon": g.lon, "prob": g.prob} for g in guesses[1:]],
        )
        if readings := getattr(locator, "last_readings", None):
            loc.clues, loc.clue_countries = readings[0].clues, readings[0].top
    if geocode:
        loc.place = reverse_geocode(loc.lat, loc.lon)
        for alt in loc.alternatives:
            alt["place"] = str(reverse_geocode(alt["lat"], alt["lon"]))
    return loc
