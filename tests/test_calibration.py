import numpy as np

from geolocate.calibration import calibrate
from geolocate.same_place import Evidence, FuseSettings, describe

PARIS, ROME = (48.86, 2.35), (41.90, 12.50)


def ev(*pts, method="streetclip"):
    return Evidence(np.array([p for p, _ in pts], float), np.array([w for _, w in pts]), method)


def test_calibration_is_ordered_and_bounded():
    c = [calibrate(s) for s in (0.0, 0.1, 0.5, 0.9, 1.0)]
    assert c == sorted(c) and 0 < c[0] and c[-1] < 1
    assert calibrate(0.5) < 0.5  # the plain share is overconfident
    assert calibrate(0.8, 0.4) < calibrate(0.8, 0.1) < calibrate(0.8)  # more masked, less sure


def test_masked_fraction_lowers_confidence_but_not_the_guess():
    evs = [ev((PARIS, 0.7), (ROME, 0.3)), ev((PARIS, 0.6), (ROME, 0.4))]
    a = describe(["a", "b"], evs, FuseSettings(), geocode=False)
    b = describe(["a", "b"], evs, FuseSettings(), geocode=False, masked_fraction=0.5)
    assert (a.lat, a.lon) == (b.lat, b.lon) and a.evidence_share == b.evidence_share
    assert [(x["lat"], x["lon"]) for x in a.alternatives] == [(x["lat"], x["lon"]) for x in b.alternatives]
    assert b.confidence < a.confidence < a.evidence_share
    assert b.alternatives[0]["prob"] < b.confidence


def test_gps_confidence_is_not_calibrated():
    g = describe(["a"], [ev((PARIS, 1.0), method="exif")], FuseSettings(), geocode=False, masked_fraction=0.5)
    assert g.source == "exif" and g.confidence > 0.99
