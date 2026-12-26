"""Location clues in document text: place names, countries, dates, addresses.

Photos in documents usually come with words around them: a caption, a cover
letter, a property listing, an invoice. This module turns that text into

- `places`: towns and cities found in an offline gazetteer (the GeoNames
  cities1000 table that `reverse_geocoder` already ships, ~145k places), each
  with its candidate coordinates. Ambiguous names (Paris, France / Paris,
  Texas) keep all candidates; the photos decide between them later.
- `countries`: country names mentioned (pycountry).
- `dates`: dates in common formats, for the report and for matching known trips (trips.py).
- `addresses`: only *how many* street-address-like strings were seen. The
  addresses themselves are never stored or printed: the tool stays at city
  level, and a street address next to a photo of a home is exactly the kind of
  detail that should not be republished.

Nothing is sent anywhere; personal names in the text are never kept, only the
clues above.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

# Capitalised words that are also town names somewhere and cause false hits in
# English/Portuguese/Spanish document text. Lower-cased, accents removed.
STOPWORDS = set(
    """
    page date dear from re subject mail email phone fax total note notes exhibit file files case
    street road avenue house home office hotel center centre north south east west new old
    january february march april may june july august september october november december
    monday tuesday wednesday thursday friday saturday sunday the and for with this that
    victoria union mission university hospital church park lake beach island port bay hill
    paradise independence liberty friendship hope plain unity providence progress
    best good bom boa santa santo central nova grande
    """.split()
)
MIN_NAME_LEN = 4

ADDRESS_RE = re.compile(
    r"\b(rua|r\.|avenida|av\.|alameda|travessa|estrada|rodovia|calle|carrera|via|viale|rue|boulevard|blvd\.?|"
    r"street|st\.|road|rd\.|avenue|ave\.|lane|ln\.|drive|dr\.|way|place|pl\.|court|ct\.|strasse|straße)"
    r"\s+[\w .'-]{2,40}?,?\s*(n[º°o]\.?\s*)?\d{1,5}\b",
    re.IGNORECASE,
)
MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec"
DATE_RES = [
    re.compile(r"\b(19|20)\d\d-[01]\d-[0-3]\d\b"),
    re.compile(r"\b[0-3]?\d[/.][0-3]?\d[/.](19|20)\d\d\b"),  # day first or month first (US)
    re.compile(rf"\b({MONTHS})[a-z]*\.?\s+[0-3]?\d,?\s+(19|20)\d\d\b", re.IGNORECASE),
    re.compile(rf"\b[0-3]?\d\s+({MONTHS})[a-z]*\.?\s+(19|20)\d\d\b", re.IGNORECASE),
]
MONTH_RE = re.compile(  # "April 2005"
    r"\b(jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sept?(ember)?|oct(ober)?|nov(ember)?|"
    r"dec(ember)?)\.?,?\s+(19|20)\d\d\b", re.IGNORECASE)
WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ][\w'’-]*")


def fold(s: str) -> str:
    """Lower case, accents removed: 'São Paulo' -> 'sao paulo'."""
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()


@lru_cache(maxsize=1)
def gazetteer() -> dict[str, list[tuple[float, float, str, str]]]:
    """folded name -> [(lat, lon, country code, admin1)], from reverse_geocoder's table."""
    import csv
    import os

    import reverse_geocoder

    path = os.path.join(os.path.dirname(reverse_geocoder.__file__), "rg_cities1000.csv")
    table: dict[str, list] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = fold(row["name"])
            if len(name) >= MIN_NAME_LEN and name not in STOPWORDS:
                table.setdefault(name, []).append((float(row["lat"]), float(row["lon"]), row["cc"], fold(row["admin1"])))
    return table


@lru_cache(maxsize=1)
def country_names() -> dict[str, str]:
    """folded country name -> ISO alpha-2 code."""
    import pycountry

    out = {}
    for c in pycountry.countries:
        for n in (c.name, getattr(c, "common_name", None), getattr(c, "official_name", None)):
            if n:
                out[fold(n)] = c.alpha_2
    out.update({"usa": "US", "u.s.a.": "US", "united states of america": "US", "uk": "GB", "brasil": "BR",
                "england": "GB", "scotland": "GB", "russia": "RU", "south korea": "KR", "virgin islands": "VI"})
    return out


@dataclass
class TextClues:
    places: Counter = field(default_factory=Counter)  # gazetteer name -> mentions
    countries: Counter = field(default_factory=Counter)  # ISO code -> mentions
    dates: Counter = field(default_factory=Counter)  # date string -> mentions
    addresses: int = 0  # street-address-like strings seen (never stored)

    def __iadd__(self, other: "TextClues"):
        self.places += other.places
        self.countries += other.countries
        self.dates += other.dates
        self.addresses += other.addresses
        return self

    def scaled(self, w: float) -> "TextClues":
        """Copy with mention counts multiplied by w (for text further from a photo)."""
        def mul(c):
            return Counter({k: v * w for k, v in c.items()})
        return TextClues(mul(self.places), mul(self.countries), mul(self.dates), self.addresses)

    def to_json(self) -> dict:
        return {
            "places": dict(self.places.most_common()),
            "countries": dict(self.countries.most_common()),
            "dates": dict(self.dates.most_common()),
            "addresses": self.addresses,
        }

    @classmethod
    def from_json(cls, d: dict) -> "TextClues":
        return cls(Counter(d["places"]), Counter(d["countries"]), Counter(d["dates"]), d["addresses"])

    @property
    def empty(self) -> bool:
        return not (self.places or self.countries or self.dates or self.addresses)


def read_clues(text: str) -> TextClues:
    """Clues in one piece of text."""
    out = TextClues()
    if not text or not text.strip():
        return out
    out.addresses = len(ADDRESS_RE.findall(text))
    for r in DATE_RES:
        for m in r.finditer(text):
            out.dates[m.group(0)] += 1
    for m in MONTH_RE.finditer(DATE_RES[-1].sub(" ", text)):  # not the end of "12 April 2005"
        out.dates[m.group(0)] += 1
    gaz, countries = gazetteer(), country_names()
    words = [(m.group(0), m.start()) for m in WORD_RE.finditer(text)]
    i = 0
    while i < len(words):
        hit = None
        for n in (4, 3, 2, 1):  # longest match first: "Sao Jose dos Campos" before "Campos"
            chunk = words[i : i + n]
            if len(chunk) < n or not chunk[0][0][0].isupper():
                continue
            name = fold(" ".join(w for w, _ in chunk))
            if name in countries:
                out.countries[countries[name]] += 1
                hit = n
                break
            # single words need 5+ letters: short ones ("Pace", "Mims") are mostly OCR noise
            if name in gaz and (n > 1 or len(name) >= 5):
                out.places[name] += 1
                hit = n
                break
        i += hit or 1
    return out


def text_evidence(clues: TextClues, max_candidates: int = 200):
    """Candidate points and weights from place names, or None.

    Each mention spreads its weight over the name's candidates. Candidates in
    a country (or state) that the text also mentions get 5x the weight, so
    'Paris ... France' prefers Paris, France."""
    gaz = gazetteer()
    pts, w = [], []
    states = {fold(p) for p in clues.places}
    for name, n in clues.places.items():
        cands = gaz.get(name, [])
        if not cands or len(cands) > max_candidates:
            continue
        boost = np.array([5.0 if (cc in clues.countries or a1 in states) else 1.0 for _, _, cc, a1 in cands])
        pts += [(lat, lon) for lat, lon, _, _ in cands]
        w += list(n * boost / boost.sum())
    if not pts:
        return None
    from .same_place import Evidence

    w = np.asarray(w, float)
    return Evidence(np.asarray(pts, float), w / w.sum(), "text")
