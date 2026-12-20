"""Choose better among GeoCLIP's guesses using a second opinion on the country.

GeoCLIP often has the right place among its top guesses but not first (the
baseline's best-of-top-5 median error is half its top-1 error). A country
classifier is good at a different thing: telling Brazil from Portugal from
road markings, vegetation and architecture. We combine the two.

For each of GeoCLIP's top-n candidate points ``i`` in country ``c(i)``:

    score(i) = log p_geoclip(i)
             + country_mass_weight * log(sum of p_geoclip over GeoCLIP's candidates in c(i))
             + country_weight      * log p_country(c(i))

- ``country_weight`` says how much to trust the country classifier.
- ``country_mass_weight`` lets GeoCLIP's own many small votes for one country
  add up, instead of only looking at single points.

Both weights are tuned on a separate tuning sample, never on the test photos
(see scripts/tune_rerank.py), and stored in DEFAULT_WEIGHTS.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-12


@dataclass(frozen=True)
class RerankWeights:
    country_weight: float
    country_mass_weight: float
    top_n: int = 1000


# Tuned on a 500-photo OSV-5M tuning sample disjoint from the test sample.
DEFAULT_WEIGHTS = {
    "clip": RerankWeights(country_weight=1.5, country_mass_weight=2.0, top_n=100),
    "streetclip": RerankWeights(country_weight=3.0, country_mass_weight=2.0, top_n=1000),
}


def rerank(
    top_idx: np.ndarray,
    top_p: np.ndarray,
    country_p: np.ndarray,
    cc_idx: np.ndarray,
    w: RerankWeights,
    clue_p: np.ndarray | None = None,
    clue_weight: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reorder one photo's candidates. Returns (gallery indices, new probabilities), best first.

    top_idx, top_p: GeoCLIP's top-n gallery indices and probabilities.
    country_p:      country classifier probabilities (one per country column).
    cc_idx:         for every gallery point, its country column.
    clue_p:         optional country prior from the clue reader (clues.py),
                    one per country column, added with weight `clue_weight`.
    """
    top_idx, top_p = top_idx[: w.top_n], top_p[: w.top_n]
    cols = cc_idx[top_idx]
    score = np.log(top_p + EPS)
    if w.country_mass_weight:
        mass = np.bincount(cols, weights=top_p, minlength=len(country_p))
        score = score + w.country_mass_weight * np.log(mass[cols] + EPS)
    if w.country_weight:
        score = score + w.country_weight * np.log(country_p[cols] + EPS)
    if clue_p is not None and clue_weight:
        score = score + clue_weight * np.log(clue_p[cols] + EPS)
    order = np.argsort(-score, kind="stable")
    s = score[order]
    probs = np.exp(s - s.max())
    return top_idx[order], probs / probs.sum()


class CountryRerankedLocator:
    """GeoCLIP + zero-shot country classifier. Same interface as GeoCLIPLocator."""

    def __init__(self, backbone: str = "clip", weights: RerankWeights | None = None, device: str | None = None):
        from .country import CountryClassifier, country_index, gallery_countries
        from .model import GeoCLIPLocator

        self.geo = GeoCLIPLocator(device=device)
        gallery_codes = gallery_countries(self.geo._gallery)
        codes = sorted(set(gallery_codes))
        self.backbone = backbone
        if backbone == "clip":
            enc = self.geo.model.image_encoder
            self.country = CountryClassifier(enc.CLIP, enc.image_processor, codes, self.geo.device)
        elif backbone == "streetclip":
            self.country = CountryClassifier.streetclip(codes, self.geo.device)
        else:
            raise ValueError(f"unknown backbone {backbone!r}")
        self.cc_idx = country_index(codes, gallery_codes)
        self.weights = weights or DEFAULT_WEIGHTS[backbone]

    def predict_raw(self, images):
        """GeoCLIP top-n and country probabilities, before combining (used for tuning)."""
        idx, p, clip_feats = self.geo.predict_raw(images, top_n=self.weights.top_n)
        if self.backbone == "clip":
            cp = self.country.probs_from_features(clip_feats)
        else:
            cp = self.country.predict(images)
        return idx.cpu().numpy(), p.cpu().numpy(), cp.cpu().numpy()

    def predict(self, images, top_k: int = 5, clue_ps=None, clue_weight: float = 0.0):
        """clue_ps: optional per-photo country priors over self.country.codes (see clues.py)."""
        idx, p, cp = self.predict_raw(images)
        self.last_country_p = cp  # kept for the MP16 reranker (mp16.py)
        out = []
        for n, (i, pr, c) in enumerate(zip(idx, p, cp)):
            clue_p = clue_ps[n] if clue_ps is not None else None
            new_idx, new_p = rerank(i, pr, c, self.cc_idx, self.weights, clue_p, clue_weight)
            out.append(self.geo.guesses(new_idx[:top_k], new_p[:top_k]))
        return out

    def predict_path(self, path, top_k: int = 5):
        from PIL import Image

        with Image.open(path) as im:
            return self.predict([im], top_k)[0]
