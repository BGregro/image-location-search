from datetime import date

import numpy as np
import pytest

from geolocate.collection import trip_text
from geolocate.same_place import Evidence, fuse
from geolocate.season import MAX_FIT, SeasonReading, climate
from geolocate.trips import TripPrior, TripSettings, Visit

BOSTON, SAO_PAULO, SINGAPORE, SYDNEY = [42.4, -71.1], [-23.55, -46.63], [1.35, 103.8], [-33.9, 151.2]
JAN, JUL = date(2002, 1, 15), date(2002, 7, 15)
SNOWY = SeasonReading(-3, 7, 50, 14, 9)
WARM = SeasonReading(26, 5, 0.05, 14, 9)


def test_climate_knows_hemispheres_and_snow():
    t, s = climate().on(*BOSTON, [JAN, JUL])
    assert t[0] < 3 and t[1] > 18 and s[0] > 0.2 and s[1] == 0
    t, _ = climate().on(*SYDNEY, [JAN, JUL])
    assert t[0] > t[1] + 5
    dec, jan = climate().on(*BOSTON, [date(2002, 12, 31), date(2003, 1, 1)])[0]
    assert abs(dec - jan) < 0.5  # no jump at new year


def test_fit_prefers_the_right_season_and_is_bounded():
    assert 1 < SNOWY.fit(*BOSTON, [JAN]) <= MAX_FIT
    assert 1 / MAX_FIT <= SNOWY.fit(*BOSTON, [JUL]) < 1
    assert WARM.fit(*SYDNEY, [JAN]) > 1 > WARM.fit(*SYDNEY, [JUL])


def test_no_seasons_or_visits_all_year_say_nothing():
    assert WARM.fit(*SINGAPORE, [JAN]) == pytest.approx(1, abs=0.2)
    all_year = [date(2002, m, 15) for m in range(1, 13)]
    assert SNOWY.fit(*BOSTON, all_year) == pytest.approx(1, abs=0.05)


def test_season_scales_the_bonus_but_never_below_none():
    p = TripPrior([Visit("Boston", *BOSTON, JAN, JAN)])
    at = np.array([BOSTON])
    winter, plain, summer = (float(np.exp(p(at, (), s))[0]) for s in (SNOWY, None, WARM))
    assert winter > plain > summer >= 1
    assert plain == pytest.approx(TripSettings().visited, rel=0.01)
    known = TripPrior([Visit("Boston", *BOSTON)])  # a known place without dates: season says nothing
    assert np.exp(known(at, (), SNOWY))[0] == pytest.approx(plain)


def test_season_decides_between_two_visited_places():
    ev = Evidence(np.array([BOSTON, SAO_PAULO]), np.array([0.45, 0.55]), "geoclip")
    p = TripPrior([Visit("Boston", *BOSTON, JAN, JAN), Visit("Sao Paulo", *SAO_PAULO, JAN, JAN)])
    pts, _, _, picks = fuse([ev], prior=lambda q: p(q))
    assert pts[picks[0][0]].tolist() == SAO_PAULO
    pts, _, _, picks = fuse([ev], prior=lambda q: p(q, (), SNOWY))
    assert pts[picks[0][0]].tolist() == BOSTON


def test_report_says_how_many_stays_fit():
    p = TripPrior([Visit("Boston", *BOSTON, JAN, JAN), Visit("Boston", *BOSTON, JUL, JUL)])
    e = p.explain(*BOSTON, season=SNOWY)
    assert e["stays"] == 2 and e["season"]["stays_fitting"] == 1
    text = trip_text({"trips": {"support": e, "moved": False, "without": None}})
    assert "2 stays, 1 fit the season: cold, snow on the ground" in text


def test_reader_skips_indoor_photos():
    from geolocate.season import HERE, SeasonReader

    if not (HERE / "season.npz").exists():
        pytest.skip("not trained yet")
    r = SeasonReader()
    w = r.z["outdoor_w"] / np.linalg.norm(r.z["outdoor_w"])
    assert r.read([-w]) is None
    assert r.read([w, -w]) == r(w)
