"""Guess where a photo was taken: EXIF GPS first, then the GeoCLIP model."""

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
    source: str  # "exif" or "geoclip"
    confidence: float | None  # model probability of the top guess; None for EXIF
    place: Place | None = None
    alternatives: list[dict] = field(default_factory=list)

    @property
    def map_url(self) -> str:
        return map_link(self.lat, self.lon)


_locator = None


def _get_locator():
    global _locator
    if _locator is None:
        from .model import GeoCLIPLocator

        _locator = GeoCLIPLocator()
    return _locator


def locate(path: str | Path, top_k: int = 5, use_exif: bool = True, geocode: bool = True) -> Location:
    """Best guess of where the photo at `path` was taken."""
    if use_exif and (gps := read_gps(path)):
        loc = Location(gps[0], gps[1], source="exif", confidence=None)
    else:
        guesses = _get_locator().predict_path(path, top_k=top_k)
        best = guesses[0]
        loc = Location(
            best.lat,
            best.lon,
            source="geoclip",
            confidence=best.prob,
            alternatives=[{"lat": g.lat, "lon": g.lon, "prob": g.prob} for g in guesses[1:]],
        )
    if geocode:
        loc.place = reverse_geocode(loc.lat, loc.lon)
        for alt in loc.alternatives:
            alt["place"] = str(reverse_geocode(alt["lat"], alt["lon"]))
    return loc
