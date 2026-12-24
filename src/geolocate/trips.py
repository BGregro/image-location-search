"""Known trips and known places as a gentle nudge between a photo's own candidates.

Some document collections come with public records of where the photos could have
been taken: flight logs, travel bookings, a list of properties. This module turns
them into a table of *places and dates* and uses it to choose between the places
the photos already suggest.

Rules, on purpose:

- **Places and dates only.** `geolocate-trips` reads the date, the airports and
  the aircraft of a flight list. Passenger columns are never read or stored, so
  no travel history of a person is built, and nothing here depends on who is in
  a photo (people are masked anyway).
- **A nudge, never a verdict.** A trip multiplies the odds of the candidates near
  it by a bounded factor (`TripSettings`). It adds no candidates of its own, and
  a place missing from the records is never penalised: records are incomplete.
- **Season check.** Without a photo date, the season the photos show (season.py) is
  compared with all documented stays at each place, on average. Stays that fit raise the
  place's bonus and stays that don't shrink it, but never below no bonus at all: the photo
  may come from a visit nobody recorded.
- **No borrowed confidence.** The confidence shown for the chosen place counts the
  photo and text evidence only (see collection.locate_group).

File format (CSV): `place,lat,lon,start,end,source`. Dates are YYYY-MM-DD and may
be empty: a row without dates is a known place, visited at an unknown time. A JSON
file {"places": {id: {name, lat, lon, ...}}} (known_places.json) is read the same way.
"""

from __future__ import annotations

import calendar
import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .same_place import cross_km
from .season import SeasonReading

FIELDS = ["place", "lat", "lon", "start", "end", "source"]
COORD_DECIMALS = 1  # city level, as everywhere in the collection tools


@dataclass(frozen=True)
class TripSettings:
    radius_km: float = 75.0  # an airport serves places this far away (halves the bonus at ~50 km)
    visited: float = 2.0  # odds factor for a place visited once, date unknown or not matching
    often: float = 3.0  # ... for the most visited places
    dated: float = 8.0  # odds factor when the photo's date falls in a stay there
    window_days: int = 3  # slack around a stay (dates in documents are often a few days off)
    max_stay_days: int = 30  # an aircraft parked longer than this says little about the travellers


@dataclass(frozen=True)
class Visit:
    place: str
    lat: float
    lon: float
    start: date | None = None
    end: date | None = None
    source: str = ""


# --- Dates ---------------------------------------------------------------------------

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}


def _date(y, m, d) -> date | None:
    try:
        return date(int(y), int(m), int(d))
    except ValueError:
        return None


def parse_dates(text: str) -> list[tuple[date, date]]:
    """A date string from doc_clues -> possible (first day, last day) ranges.

    '12/03/2005' is 12 March or 3 December, so it gives both; 'April 2005' gives
    the whole month."""
    t = text.strip()
    if m := re.fullmatch(r"(\d{4})[-:](\d\d)[-:](\d\d)", t):
        days = [_date(*m.groups())]
    elif m := re.fullmatch(r"(\d{1,2})[/.](\d{1,2})[/.](\d{4})", t):
        a, b, y = m.groups()
        days = [_date(y, b, a), _date(y, a, b)]
    elif m := re.fullmatch(r"([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})", t):
        days = [_date(m[3], MONTHS.get(m[1][:3].lower(), 0), m[2])]
    elif m := re.fullmatch(r"(\d{1,2})\s+([A-Za-z]+)\.?\s+(\d{4})", t):
        days = [_date(m[3], MONTHS.get(m[2][:3].lower(), 0), m[1])]
    elif (m := re.fullmatch(r"([A-Za-z]+)\.?,?\s+(\d{4})", t)) and m[1][:3].lower() in MONTHS:
        y, mo = int(m[2]), MONTHS[m[1][:3].lower()]
        return [(date(y, mo, 1), date(y, mo, calendar.monthrange(y, mo)[1]))]
    else:
        return []
    return [(d, d) for d in dict.fromkeys(days) if d]


# --- The visit table -----------------------------------------------------------------


def load_visits(paths) -> list[Visit]:
    """Visits from CSV files, or known places (no dates) from a known_places.json."""
    out = []
    for path in paths:
        if Path(path).suffix.lower() == ".json":
            places = json.loads(Path(path).read_text(encoding="utf-8"))["places"].values()
            out += [Visit(p["name"], float(p["lat"]), float(p["lon"]), source=Path(path).stem) for p in places]
            continue
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f)
            name = next((c for c in ("place", "name") if c in (rows.fieldnames or [])), None)
            if name is None or not {"lat", "lon"} <= set(rows.fieldnames):
                raise ValueError(f"{path}: needs the columns place,lat,lon (and optionally start,end,source)")
            for r in rows:
                start = date.fromisoformat(r["start"]) if r.get("start") else None
                end = date.fromisoformat(r["end"]) if r.get("end") else start
                out.append(Visit(r[name], float(r["lat"]), float(r["lon"]), start, end, r.get("source") or ""))
    return out


def stay_days(stays) -> list[date]:
    """The middle day of every stay that has dates."""
    return [v.start + (v.end - v.start) / 2 for v in stays if v.start]


class TripPrior:
    """Log odds factor of any point on Earth, given the visits and a photo group's dates."""

    def __init__(self, visits: list[Visit], s: TripSettings = TripSettings()):
        if not visits:
            raise ValueError("the trip list is empty")
        self.s, self.visits = s, visits
        # one row per place (0.1 degree), with its number of visits
        spots: dict[tuple[float, float], list[Visit]] = defaultdict(list)
        for v in visits:
            spots[(round(v.lat, COORD_DECIMALS), round(v.lon, COORD_DECIMALS))].append(v)
        self.latlon = np.array(list(spots), float)
        self.stays = list(spots.values())
        n = np.array([len(vs) for vs in self.stays], float)
        often = np.log1p(n) / np.log1p(n.max()) if n.max() > 1 else np.zeros(len(n))
        self.base = s.visited + (s.often - s.visited) * often

    def matches(self, dates) -> np.ndarray:
        """Per place: the best weight of any date that falls in a stay there.
        dates: [((first, last), weight 0..1)]."""
        slack = timedelta(days=self.s.window_days)
        out = np.zeros(len(self.stays))
        for i, stays in enumerate(self.stays):
            for v in stays:
                if v.start is None:
                    continue
                for (lo, hi), w in dates:
                    if w > out[i] and v.start - slack <= hi and lo <= v.end + slack:
                        out[i] = w
        return out

    def season_fit(self, season: SeasonReading | None) -> np.ndarray:
        """Per place: how well its stays, on average, fit the season in the photos (1 = no news)."""
        if season is None:
            return np.ones(len(self.stays))
        return np.array([season.fit(lat, lon, days) if (days := stay_days(stays)) else 1.0
                         for (lat, lon), stays in zip(self.latlon, self.stays)])

    def factors(self, dates=(), season: SeasonReading | None = None) -> np.ndarray:
        """Odds factor per place, at least 1. The season scales the bonus of a place whose
        stays have no date match; a matching date already says when."""
        hit = self.matches(dates)
        plain = 1 + (self.base - 1) * self.season_fit(season)
        return plain * (1 - hit) + np.maximum(self.s.dated, plain) * hit

    def __call__(self, points: np.ndarray, dates=(), season: SeasonReading | None = None) -> np.ndarray:
        """Log odds factor for each (lat, lon) row."""
        near = np.exp(-((cross_km(points, self.latlon) / self.s.radius_km) ** 2))
        return np.log1p((near * (self.factors(dates, season) - 1)).max(1))

    def explain(self, lat: float, lon: float, dates=(), season: SeasonReading | None = None) -> dict | None:
        """The record that supports a point, for the report; None if there is none nearby."""
        pt = np.array([[lat, lon]])
        gain = np.exp(-((cross_km(pt, self.latlon)[0] / self.s.radius_km) ** 2)) * (self.factors(dates, season) - 1)
        i = int(np.argmax(gain))
        if gain[i] < 0.1:
            return None
        dated = [v for v in self.stays[i] if v.start]
        out = {"place": self.stays[i][0].place, "stays": len(dated), "date_match": bool(self.matches(dates)[i] > 0),
               "odds_factor": round(float(1 + gain[i]), 2)}
        if season is not None and dated:
            la, lo = self.latlon[i]
            fits = [season.fit(la, lo, stay_days([v])) for v in dated]
            out["season"] = {"looks": season.text, "fit": round(season.fit(la, lo, stay_days(dated)), 2),
                             "stays_fitting": sum(f > 1 for f in fits)}
        return out


# --- From a flight list to visits ----------------------------------------------------

# Accepted column names, lower case. Nothing else in the file is looked at.
COLUMNS = {
    "date": ("date", "flight_date", "departure_date"),
    "from": ("from", "origin", "departure", "dep", "from_airport", "departure_airport", "origin_airport"),
    "to": ("to", "dest", "destination", "arrival", "arr", "to_airport", "arrival_airport", "destination_airport"),
    "route": ("route",),
    "aircraft": ("aircraft", "tail", "tail_number", "aircraft_tail", "registration"),
}


# Codes used in older records that the current airport table no longer has.
OLD_CODES = {"PBI": ("West Palm Beach, Florida, US", 26.683, -80.096), "KPBI": ("West Palm Beach, Florida, US", 26.683, -80.096)}


def airport_table() -> dict[str, tuple[str, float, float]]:
    """ICAO, IATA and US local codes -> (city, lat, lon), from the offline `airportsdata` package."""
    try:
        import airportsdata
    except ImportError as e:
        raise ImportError('geolocate-trips needs airport coordinates: pip install -e ".[trips]"') from e

    out = dict(OLD_CODES)
    for key in ("LID", "IATA", "ICAO"):  # later wins: ICAO codes are unique worldwide
        for code, a in airportsdata.load(key).items():
            name = ", ".join(x for x in (a["city"] or a["name"], a["subd"], a["country"]) if x)
            out[code.upper()] = (name, a["lat"], a["lon"])
    return out


def read_flights(path) -> tuple[list[tuple[date, str, str, str]], int]:
    """[(date, from, to, aircraft)] and the number of rows without a usable date or route."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [h.strip().lower() for h in next(reader)]
        col = {k: next((header.index(n) for n in names if n in header), None) for k, names in COLUMNS.items()}
        if col["date"] is None or (col["route"] is None and (col["from"] is None or col["to"] is None)):
            raise ValueError(f"{path}: needs a date column and either from/to or route columns; found {header}")
        flights, bad = [], 0
        for row in reader:
            def get(k):
                return row[col[k]].strip() if col[k] is not None and col[k] < len(row) else ""

            days = parse_dates(get("date")[:10])
            stops = [get("from"), get("to")] if col["from"] is not None and col["to"] is not None \
                else re.split(r"\s*(?:->|→|–|—|-|>|/)\s*", get("route"))
            stops = [x.strip().upper() for x in stops if x.strip()]
            if len(days) != 1 or days[0][0] != days[0][1] or len(stops) < 2:  # an ambiguous date is not used
                bad += 1
                continue
            flights += [(days[0][0], a, b, get("aircraft").upper()) for a, b in zip(stops, stops[1:])]
    return flights, bad


def stays_from_flights(flights, airports, source: str, s: TripSettings = TripSettings()):
    """Visits: an aircraft stays where it landed until it next takes off from there.

    When the next known flight leaves from somewhere else, a flight is missing and
    only the landing day counts. Returns (visits, unknown airport codes)."""
    by_tail = defaultdict(list)
    for i, f in enumerate(flights):
        by_tail[f[3]].append((f[0], i, f))
    visits, unknown = set(), set()

    def add(code, start, end):
        if code not in airports:
            unknown.add(code)
            return
        name, lat, lon = airports[code]
        visits.add(Visit(name, round(lat, COORD_DECIMALS), round(lon, COORD_DECIMALS), start, end, source))

    for legs in by_tail.values():
        legs = [f for *_, f in sorted(legs, key=lambda x: x[:2])]
        add(legs[0][1], legs[0][0], legs[0][0])
        for n, (day, _, dest, _) in enumerate(legs):
            nxt = legs[n + 1] if n + 1 < len(legs) else None
            end = nxt[0] if nxt and nxt[1] == dest and (nxt[0] - day).days <= s.max_stay_days else day
            add(dest, day, end)
            if nxt and nxt[1] != dest:
                add(nxt[1], nxt[0], nxt[0])
    return sorted(visits, key=lambda v: (v.start, v.place)), sorted(unknown)


def write_visits(visits, path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for v in visits:
            w.writerow([v.place, v.lat, v.lon, v.start or "", v.end or "", v.source])


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Turn a flight list (CSV) into a table of places and dates for geolocate-collection --trips. "
        "Passenger columns are never read.")
    ap.add_argument("flights", nargs="+", help="CSV files with a date and either from/to or route (airport codes)")
    ap.add_argument("-o", "--out", required=True, help="output CSV: " + ",".join(FIELDS))
    args = ap.parse_args(argv)
    airports, visits = airport_table(), set()
    for path in args.flights:
        flights, bad = read_flights(path)
        got, unknown = stays_from_flights(flights, airports, Path(path).stem)
        visits |= set(got)
        print(f"{path}: {len(flights)} flights -> {len(got)} stays; {bad} rows without a clear date and route, "
              f"{len(unknown)} unknown airport codes {unknown[:10]}")
    write_visits(sorted(visits, key=lambda v: (v.start, v.place)), args.out)
    print(f"{len(visits)} stays at {len({(v.lat, v.lon) for v in visits})} places -> {args.out}")


if __name__ == "__main__":
    main()
