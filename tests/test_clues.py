import numpy as np

from geolocate.clues import ClueWeights, _Trie, neighbour_weights, smoothed
from geolocate.rerank import RerankWeights, rerank
from geolocate.retrieval import vote


def test_smoothed_keeps_every_country_possible():
    p = smoothed({"FR": 1.0}, ["DE", "FR"], smooth=0.1)
    assert np.isclose(p.sum(), 1)
    assert p[0] > 0 and p[1] > p[0]


def test_neighbour_weights_favour_prior_country():
    prior = {"FR": 0.9, "DE": 0.1}
    m = neighbour_weights(prior, ["FR", "DE", "XX"], ClueWeights(weight=1, smooth=0.1))
    assert m[0] > m[1] > m[2] > 0  # unknown country gets only the smoothing floor


def test_zero_clue_weight_changes_nothing():
    m = neighbour_weights({"FR": 1.0, "DE": 0.0}, ["FR", "DE"], ClueWeights(weight=0))
    assert np.allclose(m, 1)


def test_vote_multiplier_can_flip_the_winner():
    # Two far-apart clusters; the first has slightly higher similarity.
    latlon = np.array([[48.0, 2.0], [48.01, 2.01], [52.0, 13.0], [52.01, 13.01]])
    sims = np.array([0.80, 0.80, 0.79, 0.79])
    assert vote(latlon, sims)[0][0] in (0, 1)
    flipped = vote(latlon, sims, multiplier=np.array([0.1, 0.1, 1.0, 1.0]))
    assert flipped[0][0] in (2, 3)


def test_rerank_uses_clue_prior():
    cc_idx = np.array([0, 0, 1, 1])
    top_idx, top_p = np.array([2, 0, 1, 3]), np.array([0.4, 0.3, 0.2, 0.1])
    even = np.array([0.5, 0.5])
    idx, _ = rerank(top_idx, top_p, even, cc_idx, RerankWeights(1, 0))
    assert idx[0] == 2
    idx, _ = rerank(top_idx, top_p, even, cc_idx, RerankWeights(1, 0), clue_p=np.array([0.9, 0.1]), clue_weight=1)
    assert idx[0] == 0


def test_trie_tracks_shared_prefixes():
    t = _Trie()
    t.add([1, 2], "US")
    t.add([1, 3], "GB")
    t.add([4], "GN")
    t.add([4, 5], "GW")
    assert set(t.children[1].codes) == {"US", "GB"}
    assert t.children[4].ends == "GN"
    assert t.children[4].children[5].ends == "GW"
