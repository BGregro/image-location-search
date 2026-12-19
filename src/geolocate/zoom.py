"""Zoom in: check each of `auto`'s top guesses against real street photos there.

`auto` usually has the right area among its top 5 guesses, but not always
first (on OSV-5M its best-of-5 error is much lower than its top-1 error). For
each guess we fetch openly licensed Mapillary street photos spread over a
~11 km box around it (mapillary.py), embed them with the same SigLIP2 +
Chipoint model the street lookup uses (retrieval.py), and ask: how much does
this area look like the photo?

    zoom score(guess) = mean of its 3 most similar local photos
    new score(guess)  = log p(guess) + weight * zoom score(guess)

A guess with no Mapillary photos around it gets the lowest zoom score among
the photo's other guesses (no coverage is weak evidence against a street
photo). Optionally, a guess whose best local match is at least `snap_sim`
similar moves to that photo's position: a close match can pin the street.

Street and everyday photos get separate weights, chosen by
scripts/eval_zoom.py with 2-fold cross-validation. Opt-in (`--method zoom`):
it needs a Mapillary token, sends guessed coordinates (never the photo) to
Mapillary, and is slow on CPU (~80 small photos to embed per input photo,
cached after the first time).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

EPS = 1e-12
TOP_LOCAL = 3


@dataclass(frozen=True)
class ZoomSettings:
    # Placeholders until scripts/eval_zoom.py has been run; then copy its
    # "weights_tuned_on_all" here (results/zoom/summary_zoom.json).
    weight_street: float = 10.0
    weight_everyday: float = 0.0
    snap_sim_street: float | None = None
    snap_sim_everyday: float | None = None
    guesses: int = 5  # how many of auto's guesses to zoom into
    per_guess: int = 16  # Mapillary photos per guess
    half_deg: float = 0.05  # half the box height in degrees (~5.5 km)
    towers: tuple = ("so400m256",)  # small tower only: ~6x faster than both

    def for_kind(self, street: bool) -> tuple[float, float | None]:
        if street:
            return self.weight_street, self.snap_sim_street
        return self.weight_everyday, self.snap_sim_everyday


def zoom_scores(local_sims: list[np.ndarray]) -> np.ndarray:
    """One score per guess: mean of its TOP_LOCAL best similarities.
    Guesses without local photos get the lowest score of the others (0 if none have any)."""
    z = np.array([np.sort(s)[-TOP_LOCAL:].mean() if len(s) else np.nan for s in local_sims], dtype=np.float64)
    if np.isnan(z).all():
        return np.zeros(len(z))
    return np.where(np.isnan(z), np.nanmin(z), z)


def zoom_rerank(
    latlon: np.ndarray,
    probs: np.ndarray,
    local_latlon: list[np.ndarray],
    local_sims: list[np.ndarray],
    weight: float,
    snap_sim: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reorder one photo's guesses. Returns (order, new (G, 2) positions in that order, new probs).

    latlon: (G, 2) guesses, best first; probs: (G,) their probabilities.
    local_latlon[g]: (m, 2) Mapillary photos around guess g; local_sims[g]: (m,) their similarity to the photo.
    With weight 0 and no snapping the guesses come back unchanged.
    """
    latlon = np.asarray(latlon, dtype=np.float64).copy()
    probs = np.asarray(probs, dtype=np.float64)
    score = np.log(probs + EPS)
    if weight:
        score = score + weight * zoom_scores(local_sims)
    if snap_sim is not None:
        for g, (ll, s) in enumerate(zip(local_latlon, local_sims)):
            if len(s) and s.max() >= snap_sim:
                latlon[g] = ll[int(np.argmax(s))]
    order = np.argsort(-score, kind="stable")
    s = score[order]
    p = np.exp(s - s.max())
    return order, latlon[order], p / p.sum() * probs.sum()


class Zoomer:
    """Fetches and embeds the Mapillary photos around a guess, with an embedding cache."""

    def __init__(self, retrieval, settings: ZoomSettings = ZoomSettings(), client=None):
        from .mapillary import MapillaryClient

        self.retrieval, self.settings = retrieval, settings
        self.client = client or MapillaryClient()
        self.emb_dir = self.client.cache / "embeddings" / "+".join(settings.towers)

    def query_vectors(self, queries: list, n: int) -> list:
        """Photo n's vectors for the zoom towers, from all-tower query vectors."""
        names = self.retrieval.tower_names
        return [queries[names.index(t)][n].numpy() for t in self.settings.towers]

    def embed_photos(self, photos) -> np.ndarray:
        """((m, T, 512) embeddings, the m photos they belong to), cached per photo.
        Photos whose thumbnail can't be fetched are left out."""
        out: list = [None] * len(photos)
        todo = []
        for i, p in enumerate(photos):
            f = self.emb_dir / f"{p.id}.npy"
            if f.exists():
                out[i] = np.load(f).astype(np.float32)
            else:
                todo.append(i)
        import urllib.error
        from concurrent.futures import ThreadPoolExecutor

        from PIL import UnidentifiedImageError

        def fetch(i):
            try:
                return i, self.client.thumbnail(photos[i])
            except (urllib.error.HTTPError, UnidentifiedImageError, KeyError):
                # A missing or broken thumbnail just drops that photo. Network
                # failures (after retries) are raised, so an outage can't
                # silently produce neighbourhoods with photos missing.
                return i, None

        for start in range(0, len(todo), 16):
            batch = todo[start : start + 16]
            with ThreadPoolExecutor(8) as pool:  # downloads wait on the network, not the CPU
                got = [(i, im) for i, im in pool.map(fetch, batch) if im is not None]
            ok, ims = [i for i, _ in got], [im for _, im in got]
            if not ims:
                continue
            vecs = self.retrieval.embed(ims, towers=self.settings.towers)
            stacked = np.stack([v.numpy() for v in vecs], axis=1)  # (b, T, 512)
            self.emb_dir.mkdir(parents=True, exist_ok=True)
            for i, v in zip(ok, stacked):
                np.save(self.emb_dir / f"{photos[i].id}.npy", v.astype(np.float16))
                out[i] = v
        keep = [i for i, v in enumerate(out) if v is not None]
        if not keep:
            return np.zeros((0, len(self.settings.towers), 512), dtype=np.float32), []
        return np.stack([out[i] for i in keep]), [photos[i] for i in keep]

    def prefetch(self, points, exclude_ids=(), exclude_sequences=()):
        """Run the area searches for all of a photo's guesses at once (they fill the
        cache, so the neighbourhood() calls that follow need no waiting)."""
        from concurrent.futures import ThreadPoolExecutor

        s = self.settings
        with ThreadPoolExecutor(max(len(points), 1)) as pool:
            list(pool.map(lambda p: self.client.nearby(p[0], p[1], s.half_deg, s.per_guess, exclude_ids, exclude_sequences), points))

    def neighbourhood(self, qvecs: list, lat: float, lon: float, exclude_ids=(), exclude_sequences=()):
        """(m, 2) positions and (m,) similarities of the photos around one guess."""
        s = self.settings
        photos = self.client.nearby(lat, lon, s.half_deg, s.per_guess, exclude_ids, exclude_sequences)
        emb, photos = self.embed_photos(photos)
        if not photos:
            return np.zeros((0, 2)), np.zeros(0)
        q = np.stack(qvecs)  # (T, 512)
        sims = np.einsum("mtd,td->m", emb, q) / len(qvecs)
        return np.array([[p.lat, p.lon] for p in photos]), sims

    def exclusions(self, image_id: str | None):
        """For evaluation on Mapillary-derived test sets: the photo itself and its whole sequence."""
        if not image_id:
            return (), ()
        return (image_id,), (self.client.sequence_of(image_id),)


class ZoomLocator:
    """`auto`, then zoom into its top guesses. Same interface as GeoCLIPLocator."""

    def __init__(self, settings: ZoomSettings = ZoomSettings(), client=None):
        from .mapillary import MapillaryClient
        from .router import AutoLocator

        client = client or MapillaryClient()  # fail fast on a missing token, before loading 25 GB of models
        self.auto = AutoLocator()
        self.settings = settings
        self.zoomer = Zoomer(self.auto.street, settings, client)

    def predict(self, images, top_k: int = 5, exclude_ids=None):
        """exclude_ids: optional per-photo Mapillary id whose photo and sequence must not be used (evaluation)."""
        from .model import Guess

        s = self.settings
        base = self.auto.predict(images, max(top_k, s.guesses))
        results = []
        for n, guesses in enumerate(base):
            street = bool(self.auto.last_is_street[n])
            weight, snap = s.for_kind(street)
            if not weight and snap is None:
                results.append(guesses[:top_k])
                continue
            head = guesses[: s.guesses]
            qv = self.zoomer.query_vectors(self.auto.last_queries, n)
            ex_ids, ex_seq = self.zoomer.exclusions(exclude_ids[n] if exclude_ids else None)
            self.zoomer.prefetch([(g.lat, g.lon) for g in head], ex_ids, ex_seq)
            local = [self.zoomer.neighbourhood(qv, g.lat, g.lon, ex_ids, ex_seq) for g in head]
            order, latlon, probs = zoom_rerank(
                np.array([[g.lat, g.lon] for g in head]),
                np.array([g.prob for g in head]),
                [ll for ll, _ in local],
                [sm for _, sm in local],
                weight,
                snap,
            )
            new = [
                Guess(float(la), float(lo), float(p), method=f"{head[o].method or 'auto'}+zoom")
                for o, (la, lo), p in zip(order, latlon, probs)
            ]
            results.append((new + guesses[s.guesses :])[:top_k])
        return results

    def predict_path(self, path: str | Path, top_k: int = 5):
        from PIL import Image

        with Image.open(path) as im:
            return self.predict([im], top_k)[0]
