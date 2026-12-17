from fractions import Fraction

from PIL import Image

from geolocate.exif import GPS_IFD, read_gps
from geolocate.geo import geoguessr_score, haversine_km, reverse_geocode


def test_haversine_known_distance():
    # Budapest -> Vienna is about 214 km
    d = haversine_km(47.4979, 19.0402, 48.2082, 16.3738)
    assert 205 < d < 222


def test_haversine_zero_and_antipode():
    assert haversine_km(10, 20, 10, 20) == 0
    assert abs(haversine_km(0, 0, 0, 180) - 20015) < 5


def test_geoguessr_score():
    assert geoguessr_score(0) == 5000
    assert 1800 < geoguessr_score(1500) < 1900


def _dms(x):
    d = int(x)
    m = int((x - d) * 60)
    s = (x - d - m / 60) * 3600
    return (Fraction(d), Fraction(m), Fraction(s).limit_denominator(10000))


def test_read_gps_roundtrip(tmp_path):
    img = Image.new("RGB", (8, 8))
    exif = img.getexif()
    exif[GPS_IFD] = {1: "S", 2: _dms(33.8568), 3: "E", 4: _dms(151.2153)}
    p = tmp_path / "sydney.jpg"
    img.save(p, exif=exif)
    lat, lon = read_gps(p)
    assert abs(lat + 33.8568) < 1e-3 and abs(lon - 151.2153) < 1e-3


def test_read_gps_missing(tmp_path):
    p = tmp_path / "plain.jpg"
    Image.new("RGB", (8, 8)).save(p)
    assert read_gps(p) is None


def test_reverse_geocode_country():
    assert reverse_geocode(47.4979, 19.0402).country_code == "HU"
