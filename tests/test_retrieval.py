import numpy as np

from geolocate.retrieval import VoteSettings, pairwise_km, vote


def test_pairwise_km_known_distance():
    # Paris -> London is about 344 km.
    d = pairwise_km(np.array([[48.8566, 2.3522], [51.5074, -0.1278]]))
    assert abs(d[0, 1] - 344) < 5
    assert d[0, 0] == 0


def test_cluster_beats_single_best_match():
    # The single most similar photo is in Tokyo, but three nearly-as-similar
    # photos agree on Budapest, so Budapest wins.
    latlon = np.array([[35.68, 139.69], [47.50, 19.04], [47.49, 19.05], [47.51, 19.03]])
    sims = np.array([0.80, 0.79, 0.79, 0.79])
    guesses = vote(latlon, sims)
    assert guesses[0][0] in (1, 2, 3)
    assert guesses[1][0] == 0  # Tokyo is the runner-up


def test_guesses_are_distinct_and_shares_sum_to_one():
    latlon = np.array([[0.0, 0.0], [0.01, 0.01], [10.0, 10.0], [-20.0, 30.0]])
    sims = np.array([0.5, 0.5, 0.5, 0.5])
    guesses = vote(latlon, sims, top_k=5, s=VoteSettings(radius_km=25))
    picked = [i for i, _ in guesses]
    assert len(picked) == 3  # points 0 and 1 are one place
    assert abs(sum(share for _, share in guesses) - 1) < 1e-9


def test_shares_never_exceed_one_with_overlapping_clusters():
    # Three points 20 km apart in a row: the middle one claims both neighbours.
    latlon = np.array([[0.0, 0.0], [0.0, 0.18], [0.0, 0.36]])
    guesses = vote(latlon, np.array([0.5, 0.5, 0.5]))
    assert guesses[0][0] == 1
    assert sum(share for _, share in guesses) <= 1 + 1e-9


def test_router_weights_ship_with_package():
    from geolocate.router import ROUTER_FILE, street_probability

    r = np.load(ROUTER_FILE)
    assert r["w"].shape == (1152,)  # SigLIP2 so400m feature size
    p = street_probability(np.zeros((2, 1152), dtype=np.float32), r["w"], float(r["b"]))
    assert ((0 < p) & (p < 1)).all()
