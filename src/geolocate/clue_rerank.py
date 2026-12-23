"""Clue features and place-name candidates for the MP16 reranker (scripts/eval_clue_rerank.py).

The clue reader (clues.py) gives a country distribution and the text it can read
in the photo. doc_clues.py finds place names in that text. Here they become

- extra features for every candidate of mp16_rerank.py, and
- extra candidates: the places named in the text (a shop sign that says "Lucca"
  makes Lucca a candidate even if no image model thought of it).

The offline gazetteer has no population column. `place_density` stands in for
it: how many of the 4.1M geotagged MP16 photos lie within 25 km of the place.
"""

from __future__ import annotations

import numpy as np

from .mp16_rerank import FEATURES, RADIUS_KM, candidate_features
from .same_place import cross_km

MAX_PLACE_CANDIDATES = 5  # per photo; common names have dozens of namesakes
FAR_KM = 20000.0

CLUE_FEATURES = (
    "vlm_logp",               # log of the clue reader's probability for the candidate's country
    "vlm_top",                # 1 if the candidate lies in the clue reader's top country
    "agree_x_vlm_logp",       # agree = clue reader and StreetCLIP have the same top country
    "agree_x_country_logp",
    "place_log_km",           # log1p(km to the nearest place name read in the photo); 0 if none was read
    "place_near",             # 1 if such a place lies within 25 km
    "place_near_x_density",   # ... times that place's log photo density (stand-in for population)
    "no_text_x_mp16",         # no readable text: photo level, so it acts through is_mp16
    "no_text_x_auto_logp",
)
PLACE_FEATURE = "is_place"    # 1 for a candidate that came from a place name


def unit(ll) -> np.ndarray:
    la, lo = np.radians(np.asarray(ll, float).reshape(-1, 2)).T
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


class PhotoDensity:
    """Number of MP16 photos within 25 km of a point."""

    def __init__(self, latlon: np.ndarray):
        from scipy.spatial import cKDTree

        self.tree = cKDTree(unit(latlon), balanced_tree=False, compact_nodes=False)
        self.r = 2 * np.sin(RADIUS_KM / 6371.0088 / 2)

    def __call__(self, ll) -> np.ndarray:
        ll = np.asarray(ll, float).reshape(-1, 2)
        return self.tree.query_ball_point(unit(ll), self.r, return_length=True) if len(ll) else np.zeros(0, int)


def rank_places(places: list[dict], country_p: dict, density) -> tuple[np.ndarray, np.ndarray]:
    """((n, 2) places, log1p density) from cached `places` records, most plausible first.

    A name keeps all its namesakes; they are ordered by photo density times the
    clue reader's probability of their country, so "Paris" starts with France
    unless the clues point to the US."""
    cands = [c for p in places for c in p["candidates"]]
    if not cands:
        return np.zeros((0, 2)), np.zeros(0)
    ll = np.array([c[:2] for c in cands], float)
    dens = np.asarray(density(ll), float)
    score = np.log1p(dens) + np.log([country_p.get(c[2], 0.0) + 1e-3 for c in cands])
    order = np.argsort(-score, kind="stable")
    return ll[order], np.log1p(dens[order])


def photo_candidates(auto_ll, auto_p, mp_ll, mp_p, nb_ll, nb_sims, place_ll):
    """All candidates of one photo: auto's and MP16's (as mp16_rerank), then the first
    MAX_PLACE_CANDIDATES places. Returns (candidates, base features without the country
    column filled in, is_place)."""
    extra = np.asarray(place_ll, float).reshape(-1, 2)[:MAX_PLACE_CANDIDATES]
    n = len(np.reshape(auto_ll, (-1, 2))) + len(np.reshape(mp_ll, (-1, 2))) + len(extra)
    cands, f = candidate_features(auto_ll, auto_p, mp_ll, mp_p, nb_ll, nb_sims, np.zeros(n), extra_ll=extra)
    return cands, f, np.arange(n) >= n - len(extra)


def clue_features(cands, base, cand_cc, country_p: dict, streetclip_top: str, has_text: bool,
                  place_ll, place_dens) -> np.ndarray:
    """(n, len(CLUE_FEATURES)) for one photo. base: its mp16_rerank features, country column included."""
    n = len(cands)
    col = {name: base[:, i] for i, name in enumerate(FEATURES)}
    lp = np.log(np.array([country_p.get(c, 0.0) for c in cand_cc]) + 1e-3)
    top = max(country_p, key=country_p.get) if country_p else ""
    agree = float(top == streetclip_top)
    km, near, dens = np.zeros(n), np.zeros(n), np.zeros(n)
    if len(place_ll):
        d = cross_km(cands, place_ll)
        km = np.log1p(np.minimum(d.min(1), FAR_KM))
        near = (d.min(1) <= RADIUS_KM).astype(float)
        dens = near * np.asarray(place_dens)[d.argmin(1)]
    no_text = float(not has_text)
    return np.column_stack([lp, [float(c == top) for c in cand_cc], agree * lp, agree * col["country_logp"],
                            km, near, dens, no_text * col["is_mp16"], no_text * col["auto_logp"]])
