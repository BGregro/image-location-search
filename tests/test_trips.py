from datetime import date

import numpy as np
import pytest

from geolocate.collection import CollectionSettings, group_dates, locate_group, trip_text
from geolocate.doc_clues import TextClues, read_clues
from geolocate.same_place import Evidence, FuseSettings, fuse
from geolocate.trips import (
    TripPrior,
    TripSettings,
    Visit,
    load_visits,
    parse_dates,
    read_flights,
    stays_from_flights,
    write_visits,
)

SAO_PAULO, RIO, PARIS, NAIROBI = [-23.55, -46.63], [-22.91, -43.17], [48.86, 2.35], [-1.29, 36.82]
AIRPORTS = {"AAA": ("Sao Paulo", -23.6, -46.6), "BBB": ("Paris", 49.0, 2.5), "CCC": ("Nairobi", -1.3, 36.9)}
S = TripSettings()


def visit(p, start=None, end=None):
    return Visit("x", p[0], p[1], start, end or start)


def ev(points, weights):
    w = np.array(weights, float)
    return Evidence(np.array(points, float), w / w.sum(), "retrieval")


# --- dates ---------------------------------------------------------------------------


def test_parse_dates():
    d = date(2005, 4, 12)
    for t in ("2005-04-12", "April 12, 2005", "12 Apr 2005"):
        assert parse_dates(t) == [(d, d)]
    assert {a for a, _ in parse_dates("12/03/2005")} == {date(2005, 3, 12), date(2005, 12, 3)}
    assert parse_dates("4/25/2005") == [(date(2005, 4, 25),) * 2]
    assert parse_dates("April 2005") == [(date(2005, 4, 1), date(2005, 4, 30))]
    assert parse_dates("31/31/2005") == [] and parse_dates("soon") == []


def test_read_clues_finds_us_dates_and_months():
    c = read_clues("Taken 4/25/2005. Album: June 2006. Sent 12 April 2007. Marina 2008.")
    assert set(c.dates) == {"4/25/2005", "June 2006", "12 April 2007"}


# --- the prior -----------------------------------------------------------------------


def test_factor_is_bounded_and_never_below_one():
    day = date(2005, 4, 12)
    p = TripPrior([visit(SAO_PAULO, day), visit(PARIS), visit(PARIS), visit(PARIS)])
    f = np.exp(p(np.array([SAO_PAULO, PARIS, NAIROBI]), [((day, day), 1.0)]))
    assert f[0] == pytest.approx(S.dated, rel=0.02)  # date matches
    assert f[1] == pytest.approx(S.often, rel=0.02)  # often visited, no date
    assert f[2] == pytest.approx(1)  # not in the records: no penalty


def test_date_window_and_weight():
    p = TripPrior([visit(SAO_PAULO, date(2005, 4, 10), date(2005, 4, 12))])
    at = np.array([SAO_PAULO])
    near, far = date(2005, 4, 15), date(2005, 4, 16)
    assert np.exp(p(at, [((near, near), 1.0)]))[0] > 7
    assert np.exp(p(at, [((far, far), 1.0)]))[0] < 2.1
    assert 4 < np.exp(p(at, [((near, near), 0.5)]))[0] < 6  # a date on the page counts half


def test_trip_decides_a_close_call_but_not_a_clear_one():
    prior = TripPrior([visit(SAO_PAULO)])
    close = ev([NAIROBI, SAO_PAULO], [0.55, 0.45])
    points, _, _, picks = fuse([close], prior=prior)
    assert points[picks[0][0]].tolist() == SAO_PAULO
    assert picks[0][1] == pytest.approx(0.45, abs=0.02)  # confidence is the photo's own
    clear = ev([NAIROBI, SAO_PAULO], [0.95, 0.05])
    points, _, _, picks = fuse([clear], prior=prior)
    assert points[picks[0][0]].tolist() == NAIROBI
    # a visited place that the photo doesn't suggest is never proposed
    points, _, _, picks = fuse([ev([RIO], [1])], prior=TripPrior([visit(PARIS)]))
    assert points[picks[0][0]].tolist() == RIO


def test_fuse_without_prior_is_unchanged():
    e = [ev([NAIROBI, SAO_PAULO], [0.55, 0.45]), ev([SAO_PAULO, PARIS], [0.5, 0.5])]
    a, b = fuse(e), fuse(e, prior=lambda p: np.zeros(len(p)))
    assert a[3] == b[3]


# --- flights -> visits ---------------------------------------------------------------


def test_flight_list_keeps_no_passengers(tmp_path):
    src = tmp_path / "log.csv"
    src.write_text("Date,Aircraft,From,To,Passengers\n2005-04-10,N1,BBB,AAA,Jane Roe\n2005-04-14,N1,AAA,CCC,Jane Roe\n"
                   "03/04/2005,N1,AAA,CCC,Jane Roe\n,N1,AAA,CCC,\n", encoding="utf-8")
    flights, bad = read_flights(src)
    assert len(flights) == 2 and bad == 2  # an ambiguous day/month and an empty date are dropped
    visits, unknown = stays_from_flights(flights, AIRPORTS, "log")
    out = tmp_path / "visits.csv"
    write_visits(visits, out)
    assert "Roe" not in out.read_text(encoding="utf-8")
    assert not unknown
    stay = next(v for v in load_visits([out]) if v.place == "Sao Paulo")
    assert (stay.start, stay.end) == (date(2005, 4, 10), date(2005, 4, 14))  # landed, then left


def test_missing_flight_ends_the_stay_on_the_landing_day():
    flights = [(date(2005, 4, 10), "BBB", "AAA", "N1"), (date(2005, 4, 20), "CCC", "BBB", "N1")]
    visits, _ = stays_from_flights(flights, AIRPORTS, "log")
    assert Visit("Sao Paulo", -23.6, -46.6, date(2005, 4, 10), date(2005, 4, 10), "log") in visits
    assert Visit("Nairobi", -1.3, 36.9, date(2005, 4, 20), date(2005, 4, 20), "log") in visits


def test_route_column_and_places_file(tmp_path):
    src = tmp_path / "r.csv"
    src.write_text("date,route\n2005-04-10,BBB-AAA-CCC\n", encoding="utf-8")
    assert [f[1:3] for f in read_flights(src)[0]] == [("BBB", "AAA"), ("AAA", "CCC")]
    known = tmp_path / "places.csv"
    known.write_text("name,lat,lon\nSomewhere,1.0,2.0\n", encoding="utf-8")
    assert load_visits([known]) == [Visit("Somewhere", 1.0, 2.0)]
    js = tmp_path / "known_places.json"
    js.write_text('{"places": {"x": {"name": "Somewhere", "lat": 1.0, "lon": 2.0, "years": "1998-2021"}}}')
    assert load_visits([js]) == [Visit("Somewhere", 1.0, 2.0, source="known_places")]
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        load_visits([tmp_path / "bad.csv"])


# --- in the collection tool ----------------------------------------------------------


def test_locate_group_reports_a_move_with_the_photos_own_confidence():
    photo = {"id": "a", "masked_fraction": 0.0}
    evidence = {"a": ev([NAIROBI, SAO_PAULO], [0.55, 0.45])}
    plain = locate_group([[photo]], evidence, TextClues(), FuseSettings())
    assert "trips" not in plain and "Nairobi" in plain["place"]
    loc = locate_group([[photo]], evidence, TextClues(), FuseSettings(), TripPrior([visit(SAO_PAULO)]))
    assert "Sao Paulo" in loc["place"] and loc["trips"]["moved"] and "Nairobi" in loc["trips"]["without"]
    assert loc["confidence"] < plain["confidence"] and loc["label"] == "low"
    assert "Was Nairobi" in trip_text(loc)


def test_group_dates_weights():
    clue = lambda t: TextClues(dates=__import__("collections").Counter({t: 1})).to_json()
    m = {"pages": {"a.pdf": {"5": clue("2005-04-12"), "6": clue("2005-05-01"), "40": clue("1999-01-01")}}}
    p = {"id": "1", "sources": [{"doc": "a.pdf", "page": 5}], "text_clues": clue("June 2006"), "taken": "2005-04-11"}
    got = {span[0]: w for span, w in group_dates(m, [p], CollectionSettings())}
    assert got == {date(2005, 4, 11): 1.0, date(2006, 6, 1): 1.0, date(2005, 4, 12): 0.5, date(2005, 5, 1): 0.25}


def test_airport_table_knows_renamed_airports():
    pytest.importorskip("airportsdata")
    from geolocate.trips import airport_table

    t = airport_table()
    assert t["PBI"][1] == pytest.approx(26.7, abs=0.1) and t["TEB"] == t["KTEB"]  # PBI is DJT in current tables
