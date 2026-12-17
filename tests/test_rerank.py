import numpy as np

from geolocate.rerank import RerankWeights, rerank

# Four candidate points: 0 and 1 are in country 0, 2 and 3 in country 1.
CC_IDX = np.array([0, 0, 1, 1])
TOP_IDX = np.array([2, 0, 1, 3])  # GeoCLIP's order, best first
TOP_P = np.array([0.4, 0.3, 0.2, 0.1])


def test_zero_weights_keep_geoclip_order():
    idx, p = rerank(TOP_IDX, TOP_P, np.array([0.5, 0.5]), CC_IDX, RerankWeights(0, 0))
    assert idx.tolist() == TOP_IDX.tolist()
    assert np.isclose(p.sum(), 1)


def test_confident_country_classifier_flips_choice():
    # The classifier is sure it's country 0, so the best point there (0) wins.
    idx, _ = rerank(TOP_IDX, TOP_P, np.array([0.95, 0.05]), CC_IDX, RerankWeights(1, 0))
    assert idx[0] == 0


def test_country_mass_adds_up_votes():
    # Point 2 (country 1) is GeoCLIP's single best, but country 0 holds 63% of
    # the total probability, so with mass weighting country 0's best point wins.
    top_p = np.array([0.35, 0.33, 0.30, 0.02])
    idx, _ = rerank(TOP_IDX, top_p, np.array([0.5, 0.5]), CC_IDX, RerankWeights(0, 1))
    assert idx[0] == 0


def test_top_n_limits_candidates():
    idx, _ = rerank(TOP_IDX, TOP_P, np.array([0.5, 0.5]), CC_IDX, RerankWeights(1, 0, top_n=2))
    assert len(idx) == 2
