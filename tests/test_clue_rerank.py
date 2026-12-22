import numpy as np

from geolocate.clue_rerank import CLUE_FEATURES, clue_features, photo_candidates, rank_places
from geolocate.clues import CLUE_PROMPT, CLUE_TEXT_PROMPT, clean_text, split_transcript
from geolocate.mp16_rerank import FEATURES, candidate_features

PARIS, PARIS_TX, ROME = [48.86, 2.35], [33.66, -95.56], [41.9, 12.5]


def base():
    nb = np.array([PARIS] * 10 + [ROME] * 40)
    return [ROME, PARIS_TX], [0.7, 0.3], [PARIS], [1.0], nb, np.linspace(2.5, 2, 50)


def test_transcript_is_split_from_the_clue_lines():
    assert CLUE_TEXT_PROMPT != CLUE_PROMPT and "Transcript:" in CLUE_TEXT_PROMPT
    text, clues = split_transcript("Transcript: HOTEL ROMA\nBAR\nBAR\n- Signs: blue plate\nNature: pines")
    assert text == "HOTEL ROMA\nBAR"
    assert clues == "- Signs: blue plate\nNature: pines"
    assert split_transcript("Transcript: NONE\nNature: pines") == ("", "Nature: pines")
    assert split_transcript("Nature: pines") == ("", "Nature: pines")
    assert clean_text("NONE.\n\nA\nA") == "A"


def test_places_become_candidates_and_leave_the_others_unchanged():
    a = base()
    places = [{"name": "paris", "candidates": [[*PARIS_TX, "US", "texas"], [*PARIS, "FR", "ile-de-france"]]}]
    density = lambda ll: np.where(np.asarray(ll)[:, 1] > 0, 50000, 20)
    ll, dens = rank_places(places, {"FR": 0.9, "US": 0.1}, density)
    assert ll[0].tolist() == PARIS and dens[0] > dens[1]
    cands, f, is_place = photo_candidates(*a, ll)
    old_c, old_f = candidate_features(*a, np.zeros(3))
    assert is_place.tolist() == [False] * 3 + [True] * 2
    assert np.allclose(cands[:3], old_c) and np.allclose(f[:3], old_f)
    assert f[3, FEATURES.index("mp16_mass")] == 1 and f[3, FEATURES.index("is_mp16")] == 0


def test_clue_features_reward_the_read_place_and_country():
    a = base()
    ll, dens = np.array([PARIS]), np.array([10.0])
    cands, f, _ = photo_candidates(*a, np.zeros((0, 2)))
    x = clue_features(cands, f, ["IT", "US", "FR"], {"FR": 0.8, "IT": 0.2}, "IT", True, ll, dens)
    c = dict(zip(CLUE_FEATURES, x.T))
    assert x.shape == (3, len(CLUE_FEATURES))
    assert c["vlm_logp"].argmax() == 2 and c["vlm_top"].tolist() == [0, 0, 1]
    assert c["place_near"].tolist() == [0, 0, 1] and c["place_near_x_density"][2] == 10
    assert not c["agree_x_vlm_logp"].any() and not c["no_text_x_mp16"].any()
    empty = clue_features(cands, f, ["IT", "US", "FR"], {"IT": 1.0}, "IT", False, np.zeros((0, 2)), np.zeros(0))
    c = dict(zip(CLUE_FEATURES, empty.T))
    assert not c["place_log_km"].any() and c["no_text_x_mp16"].tolist() == [0, 0, 1]
