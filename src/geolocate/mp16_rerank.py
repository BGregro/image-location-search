"""Learned reranker for auto + MP16 on everyday photos (see scripts/eval_mp16_rerank.py).

The fixed combination in mp16.py (score = auto + 0.2 * MP16 votes) can't tell
when to trust MP16: its lookup is better close up but worse at country level.
This scores every candidate (auto's top 5 and MP16's top 5 vote clusters) with
a small logistic regression that predicts "within 25 km of the truth", from
cheap features, and picks the best. The model is a few numbers in
mp16_rerank.npz, scored with numpy only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .same_place import cross_km

MODEL_FILE = Path(__file__).with_name("mp16_rerank.npz")
RADIUS_KM = 25.0
EPS = 1e-6

FEATURES = (
    "auto_logp",          # log of the highest auto probability within 25 km of the candidate
    "auto_rank",          # candidate's own rank in auto's list (1-5), 6 if it is an MP16 cluster
    "mp16_mass",          # MP16 vote share within 25 km
    "mp16_rank",          # own rank among MP16 clusters (1-5), 6 if it is an auto guess
    "is_mp16",            # 1 for an MP16 cluster
    "near10",             # share of the top-10 MP16 neighbours within 25 km
    "near50",             # share of the top-50 MP16 neighbours within 25 km
    "log_dist_auto_top",  # log1p(km to auto's top guess)
    "country_logp",       # log StreetCLIP probability of the candidate's country
    # photo-level signals only matter through interactions (the argmax is per photo):
    "top1_sim_x_mp16",
    "top5_sim_x_mp16",
    "agree25_x_mp16",
    "agree200_x_mp16",
    "top1_sim_x_near10",
    "agree25_x_near10",
)


def candidate_features(auto_ll, auto_p, mp_ll, mp_p, nb_ll, nb_sims, country_logp, extra_ll=None) -> tuple[np.ndarray, np.ndarray]:
    """(candidates (n, 2), features (n, len(FEATURES))) for one photo.

    auto_ll/auto_p: auto's top guesses and probabilities (normalised over them);
    mp_ll/mp_p: MP16 vote clusters and shares; nb_ll/nb_sims: the 50 MP16
    neighbours, best first; country_logp: (n,) log country probability of each
    candidate (candidates are auto's guesses, then MP16's, then extra_ll, e.g. places
    named in the photo: clue_rerank.py)."""
    auto_ll, mp_ll = np.asarray(auto_ll, float).reshape(-1, 2), np.asarray(mp_ll, float).reshape(-1, 2)
    auto_p, mp_p = np.asarray(auto_p, float), np.asarray(mp_p, float)
    nb_ll, nb_sims = np.asarray(nb_ll, float).reshape(-1, 2), np.asarray(nb_sims, float)
    extra = np.zeros((0, 2)) if extra_ll is None else np.asarray(extra_ll, float).reshape(-1, 2)
    cands = np.concatenate([auto_ll, mp_ll, extra])
    na, nm, nx = len(auto_ll), len(mp_ll), len(extra)
    d_auto, d_mp, d_nb = cross_km(cands, auto_ll), cross_km(cands, mp_ll), cross_km(cands, nb_ll)
    is_mp = np.r_[np.zeros(na), np.ones(nm), np.zeros(nx)]
    near10 = (d_nb[:, :10] <= RADIUS_KM).mean(1)
    top1, top5 = float(nb_sims[0]), float(nb_sims[:5].mean())
    d_tops = float(cross_km(auto_ll[:1], mp_ll[:1])[0, 0]) if na and nm else 1e9
    a25, a200 = float(d_tops <= RADIUS_KM), float(d_tops <= 200)
    f = np.column_stack([
        np.log(np.where(d_auto <= RADIUS_KM, auto_p[None, :], 0).max(1, initial=0) + EPS),
        np.r_[np.arange(1, na + 1), np.full(nm + nx, 6)],
        np.where(d_mp <= RADIUS_KM, mp_p[None, :], 0).sum(1),
        np.r_[np.full(na, 6), np.arange(1, nm + 1), np.full(nx, 6)],
        is_mp,
        near10,
        (d_nb <= RADIUS_KM).mean(1),
        np.log1p(d_auto[:, 0]),
        np.asarray(country_logp, float),
        top1 * is_mp, top5 * is_mp, a25 * is_mp, a200 * is_mp,
        top1 * near10, a25 * near10,
    ])
    return cands, f


def country_logp(cands: np.ndarray, country_p: np.ndarray, codes) -> tuple[np.ndarray, list[str]]:
    """Log StreetCLIP probability of each candidate's country (reverse geocoded), and the country codes."""
    import reverse_geocoder as rg

    col = {c: i for i, c in enumerate(codes)}
    ccs = [h["cc"] for h in rg.search([tuple(map(float, x)) for x in cands], mode=1, verbose=False)]
    return np.log(np.array([country_p[col[c]] if c in col else 0.0 for c in ccs]) + 1e-6), ccs


class LinearScorer:
    """Standardise, then a linear score (logistic regression's decision function)."""

    def __init__(self, mean, scale, coef, intercept):
        self.mean, self.scale = np.asarray(mean, float), np.asarray(scale, float)
        self.coef, self.intercept = np.asarray(coef, float), float(intercept)

    def score(self, f: np.ndarray) -> np.ndarray:
        return ((np.asarray(f, float) - self.mean) / self.scale) @ self.coef + self.intercept

    def save(self, path: Path = MODEL_FILE) -> None:
        np.savez(path, mean=self.mean, scale=self.scale, coef=self.coef, intercept=self.intercept,
                 features=np.array(FEATURES))

    @classmethod
    def load(cls, path: Path = MODEL_FILE) -> "LinearScorer":
        m = np.load(path)
        if tuple(m["features"]) != FEATURES:
            raise ValueError(f"{path} was trained on other features")
        return cls(m["mean"], m["scale"], m["coef"], m["intercept"])
