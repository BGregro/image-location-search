"""Pick the best method per photo: street-level photo or everyday photo?

The street-photo lookup (retrieval.py) is far better on street-level photos
(median error 87 km vs 714 km on OSV-5M), but its gallery holds only street
photos, so on everyday photos (landmarks, nature, people) GeoCLIP + StreetCLIP
reranking is better (86 km vs 217 km on Im2GPS).

A tiny logistic-regression classifier on the lookup's own SigLIP image
features says which kind of photo it is, at no extra cost. Its weights
(router.npz) come from scripts/train_router.py, trained on photos that are in
none of our test sets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROUTER_FILE = Path(__file__).with_name("router.npz")


def street_probability(pooled: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """Probability that each photo is a street-level photo, from SigLIP features."""
    return 1 / (1 + np.exp(-(pooled @ w + b)))


def country_codes(latlon: np.ndarray) -> list[str]:
    """Country code of each (lat, lon) row, offline."""
    import reverse_geocoder as rg

    return [h["cc"] for h in rg.search([tuple(map(float, p)) for p in latlon], mode=1, verbose=False)]


class AutoLocator:
    """Same interface as GeoCLIPLocator. Routes each photo to the better method.

    clues=True also runs the clue reader (clues.py): a local vision-language
    model lists GeoGuessr-style clues and gives a country prior, which
    reorders both methods' candidates. The readings of the last batch are kept
    in `last_readings` so they can be shown to the user.
    """

    def __init__(self, threshold: float = 0.5, clues: bool = False):
        from .rerank import CountryRerankedLocator
        from .retrieval import RetrievalLocator

        r = np.load(ROUTER_FILE)
        self.w, self.b, self.threshold = r["w"], float(r["b"]), threshold
        self.street = RetrievalLocator()
        self.everyday = CountryRerankedLocator("streetclip")
        self.clue_reader = None
        self.last_readings: list = []
        self.last_queries: list = []
        self.last_is_street = np.zeros(0, dtype=bool)
        self.last_country_p: dict = {}
        if clues:
            from .clues import ClueReader

            self.clue_reader = ClueReader()

    def predict(self, images, top_k: int = 5):
        from .clues import DEFAULT_CLUE_WEIGHTS, neighbour_weights, smoothed

        readings = [self.clue_reader.read(im) for im in images] if self.clue_reader else []
        self.last_readings = readings
        queries, pooled = self.street.embed(images, with_pooled=True)
        is_street = street_probability(pooled.numpy(), self.w, self.b) >= self.threshold
        # Kept for the zoom-in step (zoom.py), which reuses the query vectors.
        self.last_queries, self.last_is_street = queries, is_street
        self.last_country_p = {}
        results: list = [None] * len(images)
        s_idx = [i for i, s in enumerate(is_street) if s]
        e_idx = [i for i, s in enumerate(is_street) if not s]
        if s_idx:
            multipliers = None
            if readings:
                cw = DEFAULT_CLUE_WEIGHTS["street"]

                def multipliers(n, latlon):
                    return neighbour_weights(readings[s_idx[n]].country_p, country_codes(latlon), cw)

            preds = self.street.predict(None, top_k, queries=[q[s_idx] for q in queries], multipliers=multipliers)
            for i, p in zip(s_idx, preds):
                results[i] = p
        if e_idx:
            clue_ps, cw = None, DEFAULT_CLUE_WEIGHTS["everyday"]
            if readings:
                codes = self.everyday.country.codes
                clue_ps = [smoothed(readings[i].country_p, codes, cw.smooth) for i in e_idx]
            preds = self.everyday.predict([images[i] for i in e_idx], top_k, clue_ps=clue_ps, clue_weight=cw.weight)
            # StreetCLIP's country probabilities per photo (rows of self.everyday.country.codes), for mp16.py.
            self.last_country_p = dict(zip(e_idx, self.everyday.last_country_p))
            for i, p in zip(e_idx, preds):
                for g in p:
                    g.method = "streetclip"
                results[i] = p
        return results

    def predict_path(self, path: str | Path, top_k: int = 5):
        from PIL import Image

        with Image.open(path) as im:
            return self.predict([im], top_k)[0]
