from pathlib import Path

import numpy as np

from geolocate.retrieval import vote
from geolocate.same_place import (
    DOES_NOT_FIT,
    FITS,
    Evidence,
    FuseSettings,
    cross_km,
    describe,
    expand_paths,
    fuse,
    street_evidence,
)

PARIS, MADRID, ROME, TOKYO = [48.86, 2.35], [40.42, -3.70], [41.90, 12.50], [35.68, 139.69]


def ev(*points_and_weights, method="retrieval"):
    pts = np.array([p for p, _ in points_and_weights], float)
    w = np.array([w for _, w in points_and_weights], float)
    return Evidence(pts, w / w.sum(), method)


def test_cross_km_known_distance():
    d = cross_km(np.array([PARIS]), np.array([PARIS, [51.5074, -0.1278]]))
    assert d[0, 0] < 1e-6 and abs(d[0, 1] - 343) < 5


def test_two_unsure_photos_agree_on_the_place_they_share():
    # Photo A: Madrid a bit more than Paris. Photo B: Rome a bit more than Paris.
    # Alone each picks the wrong city; together only Paris fits both.
    a = ev((MADRID, 0.55), (PARIS, 0.45))
    b = ev((ROME, 0.55), (PARIS, 0.45))
    points, _, _, picks = fuse([a, b])
    assert cross_km(points[[picks[0][0]]], np.array([PARIS]))[0, 0] < 1


def test_photo_from_elsewhere_is_ignored_and_flagged():
    good = [ev((PARIS, 0.6), (MADRID, 0.4)), ev((PARIS, 0.6), (ROME, 0.4)), ev((PARIS, 0.5), (MADRID, 0.5))]
    stranger = ev((TOKYO, 1.0))
    g = describe(["a", "b", "c", "x"], good + [stranger], FuseSettings(), geocode=False)
    assert abs(g.lat - PARIS[0]) < 0.01
    assert [p.verdict for p in g.photos[:3]] == [FITS] * 3
    assert g.photos[3].verdict == DOES_NOT_FIT
    assert g.photos[3].km_from_guess > 9000


def test_exif_photo_pins_the_guess():
    exif = Evidence(np.array([ROME]), np.ones(1), "exif")
    g = describe(["a", "b"], [ev((PARIS, 0.9), (ROME, 0.1)), exif], FuseSettings(), geocode=False)
    assert g.source == "exif" and (g.lat, g.lon) == tuple(ROME)
    assert g.photos[0].verdict != FITS  # the model photo preferred Paris


def test_one_street_photo_matches_plain_retrieval_vote():
    rng = np.random.default_rng(0)
    latlon = np.concatenate([rng.normal(PARIS, 0.05, (20, 2)), rng.normal(ROME, 0.05, (44, 2))])
    sims = np.concatenate([rng.uniform(0.80, 0.85, 20), rng.uniform(0.70, 0.75, 44)])
    expected = vote(latlon, sims, 1)[0][0]
    points, _, _, picks = fuse([street_evidence(latlon, sims)], FuseSettings(broad_weight=0.0))
    assert cross_km(points[[picks[0][0]]], latlon[[expected]])[0, 0] < 25


def test_confidences_are_shares():
    _, _, _, picks = fuse([ev((PARIS, 0.5), (MADRID, 0.3), (TOKYO, 0.2))], top_k=5)
    assert len(picks) == 3
    assert 0.99 < sum(c for _, c in picks) <= 1.0 + 1e-9


def test_expand_paths_reads_folders(tmp_path):
    (tmp_path / "b.jpg").write_bytes(b"")
    (tmp_path / "a.PNG").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("x")
    assert [Path(p).name for p in expand_paths([tmp_path])] == ["a.PNG", "b.jpg"]
