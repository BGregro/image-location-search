"""Geography helpers: distances, scoring, reverse geocoding and map links."""

from __future__ import annotations

import math
from dataclasses import dataclass

EARTH_RADIUS_KM = 6371.0088

# Standard geolocation accuracy thresholds (from the Im2GPS benchmark, used by
# GeoCLIP, PIGEON, OSV-5M papers): a guess "counts" at a level if it is within
# this many km of the true location.
THRESHOLDS_KM = {
    "street (1 km)": 1,
    "city (25 km)": 25,
    "region (200 km)": 200,
    "country (750 km)": 750,
    "continent (2500 km)": 2500,
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points on Earth, in km."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def geoguessr_score(distance_km: float) -> int:
    """Points for one round on the full world map (max 5000).

    This is the widely used community approximation of GeoGuessr's formula:
    5000 * exp(-d / 1492.7).
    """
    return round(5000 * math.exp(-distance_km / 1492.7))


@dataclass
class Place:
    city: str
    region: str
    country_code: str
    country: str

    def __str__(self) -> str:
        parts = [p for p in (self.city, self.region, self.country) if p]
        return ", ".join(parts)


def reverse_geocode(lat: float, lon: float) -> Place:
    """Nearest known town for a coordinate, using an offline GeoNames table.

    Offline on purpose: no API key, no rate limit, and photos stay private.
    """
    import reverse_geocoder as rg  # imported lazily: it loads a ~30 MB table

    hit = rg.search([(lat, lon)], mode=1, verbose=False)[0]
    return Place(
        city=hit.get("name", ""),
        region=hit.get("admin1", ""),
        country_code=hit.get("cc", ""),
        country=country_name(hit.get("cc", "")),
    )


def country_name(code: str) -> str:
    try:
        import pycountry

        c = pycountry.countries.get(alpha_2=code)
        return getattr(c, "common_name", None) or c.name if c else code
    except Exception:
        return code


def map_link(lat: float, lon: float) -> str:
    return f"https://www.google.com/maps?q={lat:.6f},{lon:.6f}"
