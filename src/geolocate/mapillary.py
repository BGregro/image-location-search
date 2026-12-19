"""Fetch openly licensed street photos near a point from Mapillary.

Used by the zoom-in step (zoom.py): around each of `auto`'s top guesses we look
at real street photos and check which area looks most like the input photo.

Mapillary imagery is CC BY-SA 4.0. Its API needs a free access token: create
one at https://www.mapillary.com/dashboard/developers and put it in the
MAPILLARY_TOKEN environment variable. Only the guessed coordinates are sent to
Mapillary, never the photo.

Everything fetched is cached on disk (box searches, thumbnails, sequence ids),
so re-runs and tuning need no network.
"""

from __future__ import annotations

import io
import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

API = "https://graph.mapillary.com"
TOKEN_ENV = "MAPILLARY_TOKEN"
TOKEN_HELP = (
    f"The zoom-in step needs a Mapillary access token in the {TOKEN_ENV} environment variable. "
    "Create a free one at https://www.mapillary.com/dashboard/developers."
)
FIELDS = "id,computed_geometry,geometry,sequence,thumb_256_url"  # the default (256 px thumbnails)
# The images endpoint refuses boxes larger than 0.01 square degrees, so a
# neighbourhood is searched as a grid of smaller tiles.
TILES = 2
PER_TILE = 100
MAX_PER_SEQUENCE = 2
MAX_SPLITS = 2  # how often a tile that keeps failing with HTTP 500 is split


class MissingTokenError(RuntimeError):
    pass


def _write_atomic(f: Path, data: bytes) -> None:
    """Write via a temporary file and rename, so two threads fetching the same
    tile at once can't interleave their writes into one damaged file."""
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    try:
        os.replace(tmp, f)
    except PermissionError:  # Windows: another thread holds f open; its copy is as good
        tmp.unlink(missing_ok=True)


def default_cache_dir() -> Path:
    base = os.environ.get("GEOLOCATE_CACHE") or Path.home() / ".cache" / "geolocate"
    return Path(base) / "mapillary"


@dataclass(frozen=True)
class Photo:
    id: str
    lat: float
    lon: float
    sequence: str
    thumb_url: str


def neighbourhood_box(lat: float, lon: float, half_deg: float) -> tuple[float, float, float, float]:
    """(min_lon, min_lat, max_lon, max_lat) of a roughly square box around a point.

    The longitude span is widened by 1/cos(lat) so the box is about as wide as
    it is tall on the ground. Latitude is clipped at the poles and longitude at
    ±180 (the box is cut at the antimeridian rather than wrapped).
    """
    half_lon = min(half_deg / max(math.cos(math.radians(lat)), 0.1), 180.0)
    return (
        max(lon - half_lon, -180.0),
        max(lat - half_deg, -90.0),
        min(lon + half_lon, 180.0),
        min(lat + half_deg, 90.0),
    )


def split_box(box, n: int = TILES):
    x0, y0, x1, y1 = box
    xs, ys = np.linspace(x0, x1, n + 1), np.linspace(y0, y1, n + 1)
    return [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for i in range(n) for j in range(n)]


def spread_sample(photos: list[Photo], lat: float, lon: float, n: int, max_per_sequence: int = MAX_PER_SEQUENCE) -> list[Photo]:
    """Up to n photos spread over the area: farthest-point sampling, starting
    from the photo nearest the centre, with at most `max_per_sequence` photos
    from one capture sequence (so one long drive can't fill the set)."""
    if not photos:
        return []
    pts = np.radians(np.array([[p.lat, p.lon] for p in photos]))
    scale = math.cos(math.radians(lat))

    def dist2(a, b):  # equirectangular, fine at neighbourhood scale
        return (a[..., 0] - b[0]) ** 2 + ((a[..., 1] - b[1]) * scale) ** 2

    d_centre = dist2(pts, np.radians([lat, lon]))
    chosen: list[int] = []
    per_seq: dict[str, int] = {}
    nearest = np.full(len(photos), np.inf)
    allowed = np.ones(len(photos), dtype=bool)
    while len(chosen) < n and allowed.any():
        score = -d_centre if not chosen else nearest
        i = int(np.argmax(np.where(allowed, score, -np.inf)))
        chosen.append(i)
        allowed[i] = False
        seq = photos[i].sequence
        per_seq[seq] = per_seq.get(seq, 0) + 1
        if per_seq[seq] >= max_per_sequence:
            allowed &= np.array([p.sequence != seq for p in photos])
        nearest = np.minimum(nearest, dist2(pts, pts[i]))
    return [photos[i] for i in chosen]


class MapillaryClient:
    def __init__(
        self,
        token: str | None = None,
        cache_dir: Path | None = None,
        pause: float = 0.0,
        thumb_size: int = 256,
        per_tile: int = PER_TILE,
    ):
        """thumb_size: 256 or 1024 px thumbnails. per_tile: photos asked for per
        tile (the API allows up to 2000). Other settings than the defaults get
        their own cache folders, so caches made with different settings never mix."""
        self.token = token or os.environ.get(TOKEN_ENV, "").strip()
        if not self.token:
            raise MissingTokenError(TOKEN_HELP)
        self.cache = Path(cache_dir) if cache_dir else default_cache_dir()
        self.pause = pause
        self.thumb_field = f"thumb_{thumb_size}_url"
        self.fields = f"id,computed_geometry,geometry,sequence,{self.thumb_field}"
        self.per_tile = per_tile
        default = thumb_size == 256 and per_tile == PER_TILE
        self.box_dir = self.cache / ("boxes" if default else f"boxes_t{thumb_size}_n{per_tile}")
        self.thumb_dir = self.cache / ("thumbs" if thumb_size == 256 else f"thumbs{thumb_size}")

    # --- HTTP -------------------------------------------------------------
    def _get(self, url: str, auth: bool = True, tries: int = 4) -> bytes:
        headers = {"Authorization": f"OAuth {self.token}"} if auth else {}
        for attempt in range(tries):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
                    data = r.read()
                if self.pause:
                    time.sleep(self.pause)
                return data
            except urllib.error.HTTPError as e:
                if e.code == 401:
                    raise MissingTokenError(f"Mapillary refused the token (HTTP 401). {TOKEN_HELP}") from e
                if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                # A read timeout is a plain TimeoutError (not a URLError), and a
                # dropped connection a ConnectionError: both are worth retrying.
                if attempt == tries - 1:
                    raise
            time.sleep(2**attempt)
        raise RuntimeError("unreachable")

    def _api(self, path: str, **params) -> dict:
        return json.loads(self._get(f"{API}/{path}?{urllib.parse.urlencode(params)}"))

    # --- searches ----------------------------------------------------------
    def _box_data(self, box, depth: int = 0) -> list[dict]:
        """Raw API records for one tile. Mapillary sometimes answers a dense
        tile with HTTP 500 every time; then the tile is searched as 4 smaller
        ones (up to twice), which it does answer."""
        try:
            return self._api("images", bbox=",".join(f"{v:.6f}" for v in box), fields=self.fields, limit=self.per_tile).get("data", [])
        except urllib.error.HTTPError as e:
            if e.code != 500 or depth >= MAX_SPLITS:
                raise
        seen, data = set(), []
        for sub in split_box(box):
            for d in self._box_data(sub, depth + 1):
                if d.get("id") not in seen:
                    seen.add(d.get("id"))
                    data.append(d)
        return data

    def in_box(self, box) -> list[Photo]:
        """All photos Mapillary returns for one tile (cached)."""
        key = "_".join(f"{v:.5f}" for v in box)
        f = self.box_dir / f"{key}.json"
        data = None
        if f.exists():
            try:
                data = json.loads(f.read_text())
            except ValueError:  # a damaged cache file is fetched again
                data = None
        if data is None:
            data = self._box_data(box)
            _write_atomic(f, json.dumps(data).encode())
        out = []
        for d in data:
            geom = d.get("computed_geometry") or d.get("geometry")
            if not geom:
                continue
            lon, lat = geom["coordinates"][:2]
            out.append(Photo(str(d["id"]), float(lat), float(lon), str(d.get("sequence", "")), d.get(self.thumb_field, "")))
        return out

    def nearby(
        self,
        lat: float,
        lon: float,
        half_deg: float = 0.05,
        n: int = 16,
        exclude_ids=(),
        exclude_sequences=(),
        max_per_sequence: int = MAX_PER_SEQUENCE,
    ) -> list[Photo]:
        """Up to n photos spread over a box around (lat, lon) (~11 km across by default)."""
        return spread_sample(self.all_nearby(lat, lon, half_deg, exclude_ids, exclude_sequences), lat, lon, n, max_per_sequence)

    def all_nearby(self, lat: float, lon: float, half_deg: float = 0.05, exclude_ids=(), exclude_sequences=()) -> list[Photo]:
        """Every photo the API returns for the box around (lat, lon), minus the excluded ones."""
        from concurrent.futures import ThreadPoolExecutor

        ex_ids, ex_seq = set(map(str, exclude_ids)), {s for s in map(str, exclude_sequences) if s}
        seen, photos = set(), []
        tiles = split_box(neighbourhood_box(lat, lon, half_deg))
        with ThreadPoolExecutor(len(tiles)) as pool:  # tiles are independent: fetch them at once
            found = list(pool.map(self.in_box, tiles))
        for tile_photos in found:
            for p in tile_photos:
                if p.id in seen or p.id in ex_ids or p.sequence in ex_seq:
                    continue
                seen.add(p.id)
                photos.append(p)
        return photos

    def sequence_of(self, image_id: str) -> str:
        """Capture sequence of a Mapillary image ('' if unknown). Cached."""
        f = self.cache / "sequences" / f"{image_id}.txt"
        if f.exists():
            return f.read_text()
        try:
            seq = str(self._api(str(image_id), fields="sequence").get("sequence", ""))
        except urllib.error.HTTPError as e:
            if e.code not in (400, 404):
                raise
            seq = ""
        _write_atomic(f, seq.encode())
        return seq

    def thumbnail(self, photo: Photo):
        """Thumbnail as a PIL image (cached). Thumbnail URLs expire, so a stale
        one is replaced by asking the API for a fresh URL."""
        from PIL import Image

        f = self.thumb_dir / f"{photo.id}.jpg"
        if not f.exists():
            try:
                data = self._get(photo.thumb_url, auth=False)
            except (urllib.error.HTTPError, ValueError):
                url = self._api(photo.id, fields=self.thumb_field)[self.thumb_field]
                data = self._get(url, auth=False)
            _write_atomic(f, data)
        with Image.open(io.BytesIO(f.read_bytes())) as im:
            return im.convert("RGB")
