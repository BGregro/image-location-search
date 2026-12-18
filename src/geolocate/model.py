"""GeoCLIP wrapper: turn an image into ranked GPS guesses.

GeoCLIP (Vivanco et al., NeurIPS 2023) embeds the photo with a frozen CLIP
ViT-L/14 and compares it with embeddings of 100,000 GPS points spread over the
world. The most similar points are its guesses. Weights ship inside the
`geoclip` pip package; the CLIP backbone (~1.7 GB) downloads from Hugging Face
on first use.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

# geoclip 1.3 decorates helpers with @torch.jit.script, which newer PyTorch
# releases removed. The decorator is only a speed optimisation, so a no-op
# stand-in is safe.
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn  # type: ignore[attr-defined]


@dataclass
class Guess:
    lat: float
    lon: float
    prob: float
    method: str | None = None  # which method made it, when that varies (see router.py)


class GeoCLIPLocator:
    def __init__(self, device: str | None = None, threads: int | None = None):
        from geoclip import GeoCLIP

        if threads:
            torch.set_num_threads(threads)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GeoCLIP().to(self.device).eval()
        with torch.no_grad():
            gallery = self.model.gps_gallery.to(self.device)
            # The 100K location embeddings never change, so compute them once.
            self._gallery = gallery
            self._loc_feats = F.normalize(self.model.location_encoder(gallery), dim=1)
            self._scale = self.model.logit_scale.exp()

    @torch.no_grad()
    def predict_raw(self, images: list[Image.Image], top_n: int = 1000):
        """Top-n gallery indices and probabilities, plus the plain CLIP image features.

        The CLIP features come for free (GeoCLIP computes them on the way) and
        let a zero-shot country classifier reuse them.
        """
        enc = self.model.image_encoder
        pixels = enc.preprocess_image([im.convert("RGB") for im in images]).to(self.device)
        out = enc.CLIP.get_image_features(pixel_values=pixels)
        clip_feats = out if isinstance(out, torch.Tensor) else out.pooler_output
        feats = F.normalize(enc.mlp(clip_feats), dim=1)
        probs = (self._scale * feats @ self._loc_feats.t()).softmax(dim=-1)
        top = probs.topk(top_n, dim=1)
        return top.indices, top.values, clip_feats

    def guesses(self, indices, probs) -> list[Guess]:
        gps = self._gallery[torch.as_tensor(indices)].cpu().tolist()
        return [Guess(lat, lon, float(p)) for (lat, lon), p in zip(gps, probs)]

    @torch.no_grad()
    def predict(self, images: list[Image.Image], top_k: int = 5) -> list[list[Guess]]:
        """Predict top-k locations for a batch of PIL images."""
        idx, p, _ = self.predict_raw(images, top_n=top_k)
        return [self.guesses(i, pr) for i, pr in zip(idx, p)]

    def predict_path(self, path: str | Path, top_k: int = 5) -> list[Guess]:
        with Image.open(path) as im:
            return self.predict([im], top_k)[0]
