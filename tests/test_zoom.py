import io
import json
import urllib.error
import urllib.request

import numpy as np
import pytest

from geolocate import mapillary
from geolocate.mapillary import MapillaryClient, MissingTokenError, Photo, neighbourhood_box, spread_sample
from geolocate.zoom import zoom_rerank, zoom_scores

LATLON = np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
PROBS = np.array([0.5, 0.3, 0.2])


def local(*sims):
    return [np.array([[0.0, 0.0]] * len(s)) for s in sims], [np.array(s, dtype=float) for s in sims]


def test_weight_zero_keeps_order_and_positions():
    ll, sm = local([0.1], [0.9], [0.5])
    order, latlon, p = zoom_rerank(LATLON, PROBS, ll, sm, weight=0)
    assert order.tolist() == [0, 1, 2]
    assert np.allclose(latlon, LATLON)
    assert np.isclose(p.sum(), PROBS.sum())


def test_strong_local_matches_overtake_higher_probability():
    ll, sm = local([0.1, 0.1, 0.1], [0.9, 0.9, 0.9], [0.1, 0.1, 0.1])
    order, latlon, _ = zoom_rerank(LATLON, PROBS, ll, sm, weight=10)
    assert order[0] == 1
    assert np.allclose(latlon[0], LATLON[1])


def test_snap_moves_guess_only_above_threshold():
    ll = [np.array([[10.01, 10.02], [10.05, 10.05]]), np.array([[20.01, 20.01]]), np.zeros((0, 2))]
    sm = [np.array([0.95, 0.2]), np.array([0.5]), np.zeros(0)]
    _, latlon, _ = zoom_rerank(LATLON, PROBS, ll, sm, weight=0, snap_sim=0.9)
    assert np.allclose(latlon[0], [10.01, 10.02])  # best match 0.95 >= 0.9: moved
    assert np.allclose(latlon[1], LATLON[1])  # 0.5 < 0.9: stays
    assert np.allclose(latlon[2], LATLON[2])  # no photos: stays


def test_guess_without_coverage_gets_lowest_score():
    z = zoom_scores([np.array([0.4, 0.6]), np.zeros(0), np.array([0.8])])
    assert np.isclose(z[1], 0.5)
    assert np.allclose(zoom_scores([np.zeros(0), np.zeros(0)]), 0)


def test_spread_sample_caps_photos_per_sequence():
    photos = [Photo(str(i), 50 + i * 1e-3, 5.0, "drive", "") for i in range(10)]
    photos += [Photo("x", 50.002, 5.01, "walk", "")]
    picked = spread_sample(photos, 50.0, 5.0, n=8)
    assert sum(p.sequence == "drive" for p in picked) == 2
    assert {p.id for p in picked} >= {"x"}
    assert picked[0].id == "0"  # nearest to the centre first


def test_box_is_clipped_at_poles_and_antimeridian():
    x0, y0, x1, y1 = neighbourhood_box(89.99, 179.99, 0.05)
    assert y1 == 90.0 and x1 == 180.0 and x0 < 179.99 and y0 < 89.99
    x0, _, x1, _ = neighbourhood_box(0.0, 0.0, 0.05)
    assert np.isclose(x1 - x0, 0.1)  # square at the equator


def test_missing_token_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("MAPILLARY_TOKEN", raising=False)
    with pytest.raises(MissingTokenError, match="MAPILLARY_TOKEN"):
        MapillaryClient()


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_nearby_excludes_ids_and_sequences_and_caches(monkeypatch, tmp_path):
    feature = lambda i, seq, lat: {  # noqa: E731
        "id": i, "sequence": seq, "thumb_256_url": "", "computed_geometry": {"type": "Point", "coordinates": [5.0, lat]}}
    data = {"data": [feature("1", "self", 50.0), feature("2", "self", 50.001), feature("3", "other", 50.002)]}
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req)
        assert "access_token" not in req.full_url  # token goes in a header, not the URL
        assert req.get_header("Authorization") == "OAuth secret"
        return FakeResponse(json.dumps(data).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = MapillaryClient(token="secret", cache_dir=tmp_path)
    picked = client.nearby(50.0, 5.0, exclude_ids=["1"], exclude_sequences=["self"])
    assert [p.id for p in picked] == ["3"]
    assert len(calls) == mapillary.TILES**2
    client.nearby(50.0, 5.0)
    assert len(calls) == mapillary.TILES**2  # second search served from the cache


def test_read_timeout_is_retried(monkeypatch, tmp_path):
    attempts = []

    def flaky_urlopen(req, timeout=None):
        attempts.append(1)
        if len(attempts) < 3:
            raise TimeoutError("The read operation timed out")
        return FakeResponse(json.dumps({"data": []}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", flaky_urlopen)
    monkeypatch.setattr(mapillary.time, "sleep", lambda s: None)
    assert MapillaryClient(token="t", cache_dir=tmp_path).in_box((0, 0, 0.01, 0.01)) == []
    assert len(attempts) == 3


def _feature(i, lat=0.001, lon=0.001):
    return {"id": i, "sequence": "s" + i, "thumb_256_url": "", "computed_geometry": {"type": "Point", "coordinates": [lon, lat]}}


def test_damaged_box_cache_is_fetched_again(monkeypatch, tmp_path):
    box = (0, 0, 0.01, 0.01)
    f = tmp_path / "boxes" / ("_".join(f"{v:.5f}" for v in box) + ".json")
    f.parent.mkdir(parents=True)
    f.write_text('[{"id": "1"}][{"id": "1"}]')  # two writes run together
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResponse(json.dumps({"data": [_feature("7")]}).encode()))
    assert [p.id for p in MapillaryClient(token="t", cache_dir=tmp_path).in_box(box)] == ["7"]
    assert json.loads(f.read_text())[0]["id"] == "7"  # cache repaired
    assert not list(f.parent.glob("*.tmp"))


def test_tile_that_keeps_failing_with_500_is_split(monkeypatch, tmp_path):
    big = (0, 0, 0.01, 0.01)

    def urlopen(req, timeout=None):
        if "bbox=0.000000%2C0.000000%2C0.010000%2C0.010000" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 500, "Internal Server Error", {}, None)
        return FakeResponse(json.dumps({"data": [_feature("7")]}).encode())  # same photo in every sub-tile

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(mapillary.time, "sleep", lambda s: None)
    assert [p.id for p in MapillaryClient(token="t", cache_dir=tmp_path).in_box(big)] == ["7"]


def test_large_thumbnails_and_dense_tiles_use_their_own_cache(monkeypatch, tmp_path):
    asked = []

    def urlopen(req, timeout=None):
        asked.append(req.full_url)
        rec = _feature("7") | {"thumb_1024_url": "https://example.invalid/7.jpg"}
        return FakeResponse(json.dumps({"data": [rec]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    client = MapillaryClient(token="t", cache_dir=tmp_path, thumb_size=1024, per_tile=2000)
    (photo,) = client.in_box((0, 0, 0.01, 0.01))
    assert photo.thumb_url.endswith("7.jpg")
    assert "thumb_1024_url" in asked[0] and "limit=2000" in asked[0]
    assert list((tmp_path / "boxes_t1024_n2000").glob("*.json")) and not (tmp_path / "boxes").exists()


def test_all_nearby_keeps_everything_and_nearby_caps_sequences(monkeypatch, tmp_path):
    recs = [_feature(str(i), lat=0.001 * i) | {"sequence": "one"} for i in range(1, 6)]
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResponse(json.dumps({"data": recs}).encode()))
    client = MapillaryClient(token="t", cache_dir=tmp_path)
    assert len(client.all_nearby(0.0, 0.0, exclude_ids=["1"])) == 4
    assert len(client.nearby(0.0, 0.0, n=10, max_per_sequence=3)) == 3
