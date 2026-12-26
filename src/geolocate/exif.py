"""Read GPS coordinates that cameras and phones store inside photos (EXIF)."""

from __future__ import annotations

from pathlib import Path

from PIL import ExifTags, Image

GPS_IFD = 0x8825  # EXIF tag pointing to the GPS sub-directory


def _to_degrees(value) -> float:
    """EXIF stores (degrees, minutes, seconds) as rationals."""
    d, m, s = (float(x) for x in value)
    return d + m / 60 + s / 3600


def read_date(img: Image.Image) -> str | None:
    """The day a photo was taken (YYYY-MM-DD) from its EXIF data, or None if absent."""
    try:
        value = str(img.getexif().get_ifd(0x8769).get(0x9003) or "")  # DateTimeOriginal: "2005:04:12 10:31:00"
    except Exception:
        return None
    day = value[:10].replace(":", "-")
    return day if len(day) == 10 and day[:4].isdigit() and day > "1970" else None


def read_gps(path: str | Path) -> tuple[float, float] | None:
    """Return (lat, lon) from the photo's EXIF data, or None if absent.

    Most photos shared online (social media, messaging apps, OSV-5M) have this
    stripped, which is why we need a model as a fallback.
    """
    try:
        with Image.open(path) as img:
            gps = img.getexif().get_ifd(GPS_IFD)
    except Exception:
        return None
    if not gps:
        return None

    tags = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps.items()}
    try:
        lat = _to_degrees(tags["GPSLatitude"])
        lon = _to_degrees(tags["GPSLongitude"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if str(tags.get("GPSLatitudeRef", "N")).upper().startswith("S"):
        lat = -lat
    if str(tags.get("GPSLongitudeRef", "E")).upper().startswith("W"):
        lon = -lon
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
        return None
    return lat, lon
