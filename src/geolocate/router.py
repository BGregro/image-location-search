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


class AutoLocator:
    """Same interface as GeoCLIPLocator. Routes each photo to the better method."""

    def __init__(self, threshold: float = 0.5):
        from .rerank import CountryRerankedLocator
        from .retrieval import RetrievalLocator

        r = np.load(ROUTER_FILE)
        self.w, self.b, self.threshold = r["w"], float(r["b"]), threshold
        self.street = RetrievalLocator()
        self.everyday = CountryRerankedLocator("streetclip")

    def predict(self, images, top_k: int = 5):
        queries, pooled = self.street.embed(images, with_pooled=True)
        is_street = street_probability(pooled.numpy(), self.w, self.b) >= self.threshold
        results: list = [None] * len(images)
        s_idx = [i for i, s in enumerate(is_street) if s]
        e_idx = [i for i, s in enumerate(is_street) if not s]
        if s_idx:
            preds = self.street.predict(None, top_k, queries=[q[s_idx] for q in queries])
            for i, p in zip(s_idx, preds):
                results[i] = p
        if e_idx:
            preds = self.everyday.predict([images[i] for i in e_idx], top_k)
            for i, p in zip(e_idx, preds):
                for g in p:
                    g.method = "streetclip"
                results[i] = p
        return results

    def predict_path(self, path: str | Path, top_k: int = 5):
        from PIL import Image

        with Image.open(path) as im:
            return self.predict([im], top_k)[0]
