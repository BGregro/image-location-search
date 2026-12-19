"""Guess the location by looking up the most similar photos with known GPS positions.

Chipoint v2 (https://huggingface.co/chiikabu-labs/chipoint-2, MIT licence)
publishes a "gallery": 4.89 million OSV-5M training street photos, each stored
as a 512-number vector plus its GPS position. We turn a new photo into the
same kind of vector and find its nearest neighbours in the gallery.

Each vector comes from a Google SigLIP2 image model (Apache-2.0) followed by a
small projection head from Chipoint. We use two of Chipoint's three image
models (its third, DINOv3, is behind a licence gate) and average their
similarities. The neighbours then vote: a candidate scores by how much
similar-photo weight lies within `radius_km` of it, so a tight cluster of
matches beats a single lucky one. The cluster's share of the total weight is
the confidence.

Chipoint's full pipeline also has a learned reranker, but its feature
definitions aren't published, so it is not used here.

Disk: ~21 GB downloaded on first use (two 5 GB galleries + 11 GB of SigLIP2 models).
Results: experiments/chipoint_retrieval/README.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = "chiikabu-labs/chipoint-2"
# Pinned commit, so a later upload to the repo can't silently change the model.
REVISION = "a150120cd968d48310d092caf26854f109c90b51"
COORDS_FILE = "street_gallery/gallery_all_C_so400m256.npy"

# Chipoint tower name -> Hugging Face image model it was built on. These
# checkpoints load as plain SigLIP models (fixed 256x256 input), not NaFlex.
TOWERS = {
    "so400m256": "google/siglip2-so400m-patch16-256",
    "gopt": "google/siglip2-giant-opt-patch16-256",
}
DEFAULT_TOWERS = ("so400m256", "gopt")

EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True)
class VoteSettings:
    pool: int = 64  # nearest gallery photos considered
    temperature: float = 0.02  # lower = trust the very closest matches more
    radius_km: float = 25.0  # matches this close count as the same place


def pairwise_km(latlon: np.ndarray) -> np.ndarray:
    """Great-circle distances between every pair of (lat, lon) rows, in km."""
    p = np.radians(np.asarray(latlon, dtype=np.float64))
    lat, lon = p[:, 0], p[:, 1]
    a = (
        np.sin((lat[None] - lat[:, None]) / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin((lon[None] - lon[:, None]) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def vote(
    latlon: np.ndarray,
    sims: np.ndarray,
    top_k: int = 5,
    s: VoteSettings = VoteSettings(),
    multiplier: np.ndarray | None = None,
):
    """Turn one photo's nearest neighbours into ranked, distinct guesses.

    latlon: (K, 2) positions of the neighbours; sims: (K,) their similarities.
    multiplier: optional (K,) extra weight per neighbour, e.g. from the clue
    reader's country prior (clues.py).
    Returns [(neighbour index, share of total weight)], best first. Each later
    guess is at least `radius_km` from the earlier ones.
    """
    w = np.exp((sims - sims.max()) / s.temperature)
    if multiplier is not None:
        w = w * multiplier
    near = (pairwise_km(latlon) < s.radius_km).astype(np.float64)
    alive = np.ones(len(w), dtype=bool)
    out = []
    while alive.any() and len(out) < top_k:
        # Only weight not yet claimed by an earlier guess counts, so shares add up to at most 1.
        score = near @ (w * alive)
        i = int(np.argmax(np.where(alive, score, -np.inf)))
        out.append((i, float(score[i] / w.sum())))
        alive &= near[i] == 0
    return out


class RetrievalLocator:
    """Same interface as GeoCLIPLocator: predict(images, top_k) -> [[Guess, ...], ...]."""

    def __init__(self, towers=DEFAULT_TOWERS, settings: VoteSettings = VoteSettings(), chunk: int = 500_000):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoImageProcessor, SiglipVisionModel

        def fetch(name: str) -> str:
            return hf_hub_download(REPO, name, revision=REVISION)

        self.settings, self.chunk = settings, chunk
        self.tower_names = list(towers)
        self.coords = np.load(fetch(COORDS_FILE))
        self.towers = []
        for t in towers:
            # Projection heads are plain tensors; weights_only refuses anything that could run code.
            head = torch.load(fetch(f"weights/proj_head_{t}.pt"), map_location="cpu", weights_only=True)
            gallery = np.load(fetch(f"street_gallery/proj_head_gallery_512_{t}.npy"), mmap_mode="r")
            model = SiglipVisionModel.from_pretrained(TOWERS[t]).eval()
            proc = AutoImageProcessor.from_pretrained(TOWERS[t])
            self.towers.append((model, proc, head, gallery))

    def pooled(self, images, tower: int = 0):
        """Normalized SigLIP image features of one tower (before Chipoint's head)."""
        import torch
        import torch.nn.functional as F

        model, proc, _, _ = self.towers[tower]
        with torch.no_grad():
            px = proc(images=[im.convert("RGB") for im in images], return_tensors="pt")["pixel_values"]
            return F.normalize(model(pixel_values=px).pooler_output, dim=-1)

    def embed(self, images, with_pooled: bool = False, towers=None):
        """Chipoint 512-d vectors, one tensor per tower.

        with_pooled=True also returns the first tower's SigLIP features (used by the router).
        towers: optional tower names (e.g. ("so400m256",)) to embed with only those.
        """
        import torch
        import torch.nn.functional as F

        use = self.towers if towers is None else [self.towers[self.tower_names.index(t)] for t in towers]
        out, pooled = [], None
        with torch.no_grad():
            for model, proc, head, _ in use:
                px = proc(images=[im.convert("RGB") for im in images], return_tensors="pt")["pixel_values"]
                f = F.normalize(model(pixel_values=px).pooler_output, dim=-1)
                if pooled is None:
                    pooled = f
                h = F.gelu(F.linear(f, head["net.0.weight"], head["net.0.bias"]))
                out.append(F.normalize(F.linear(h, head["net.3.weight"], head["net.3.bias"]), dim=-1))
        return (out, pooled) if with_pooled else out

    def search(self, queries: list):
        """Top `pool` gallery rows per photo by similarity averaged over towers."""
        import torch

        k = self.settings.pool
        best_v, best_i = [], []
        n = len(self.coords)
        with torch.no_grad():
            for start in range(0, n, self.chunk):
                sim = 0
                for q, (_, _, _, gallery) in zip(queries, self.towers):
                    g = torch.from_numpy(np.array(gallery[start : start + self.chunk]))
                    sim = sim + (q.half() @ g.T).float()  # fp16 matmul: ~30x faster than fp32 here
                sim = sim / len(queries)
                v, i = sim.topk(k, dim=1)
                best_v.append(v)
                best_i.append(i + start)
            v, j = torch.cat(best_v, 1).topk(k, dim=1)
            idx = torch.gather(torch.cat(best_i, 1), 1, j)
        return idx.numpy(), v.numpy()

    def predict(self, images, top_k: int = 5, queries=None, multipliers=None):
        """multipliers: optional function (photo number, (K, 2) neighbour positions) -> (K,) weights."""
        from .model import Guess

        idx, sims = self.search(queries if queries is not None else self.embed(images))
        results = []
        for n, (row_idx, row_sims) in enumerate(zip(idx, sims)):
            cand = self.coords[row_idx]
            m = multipliers(n, cand) if multipliers else None
            results.append(
                [
                    Guess(float(cand[i, 0]), float(cand[i, 1]), share, method="retrieval")
                    for i, share in vote(cand, row_sims, top_k, self.settings, m)
                ]
            )
        return results

    def predict_path(self, path: str | Path, top_k: int = 5):
        from PIL import Image

        with Image.open(path) as im:
            return self.predict([im], top_k)[0]
