"""Guess the country of a photo with a CLIP model, without any training.

CLIP models score how well an image matches a sentence. We write one sentence
per country ("A Street View photo in Japan.") and turn the scores into a
probability for each country. This is called zero-shot classification.

Two backbones are supported:

- ``clip``: OpenAI CLIP ViT-L/14. GeoCLIP already loads this exact model, so
  we can reuse its image features and the country guess costs almost nothing.
- ``streetclip``: StreetCLIP (Haas et al., 2023), the same kind of model but
  fine-tuned on 1.1M street-view photos to tell countries and cities apart.
  Stronger, but a second ~1.7 GB model and roughly doubles the time per photo.
  Licence: CC BY-NC 4.0 (non-commercial use only).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

STREETCLIP = "geolocal/StreetCLIP"
CACHE_DIR = Path.home() / ".cache" / "geolocate"

# Averaging several phrasings ("prompt ensembling") makes zero-shot CLIP more
# robust than relying on one sentence.
PROMPTS = [
    "A Street View photo in {}.",
    "A photo taken in {}.",
    "A road in {}.",
]

# Names pycountry lacks or spells in ways CLIP saw less often online.
NAME_OVERRIDES = {
    "XK": "Kosovo",
    "RU": "Russia",
    "KR": "South Korea",
    "KP": "North Korea",
    "TW": "Taiwan",
    "VN": "Vietnam",
    "LA": "Laos",
    "IR": "Iran",
    "SY": "Syria",
    "BO": "Bolivia",
    "VE": "Venezuela",
    "TZ": "Tanzania",
    "MD": "Moldova",
    "CZ": "Czech Republic",
    "US": "the United States",
    "GB": "the United Kingdom",
    "AE": "the United Arab Emirates",
    "NL": "the Netherlands",
    "PH": "the Philippines",
    "DO": "the Dominican Republic",
    "CD": "the Democratic Republic of the Congo",
    "CG": "the Republic of the Congo",
}


def country_label(code: str) -> str:
    if code in NAME_OVERRIDES:
        return NAME_OVERRIDES[code]
    from .geo import country_name

    return country_name(code)


def gallery_countries(gallery: torch.Tensor) -> list[str]:
    """Country code of each of GeoCLIP's 100K candidate locations (cached on disk)."""
    arr = gallery.cpu().numpy()
    key = f"gallery_cc_{len(arr)}_{float(arr.sum()):.4f}.json"
    path = CACHE_DIR / key
    if path.exists():
        return json.loads(path.read_text())
    import reverse_geocoder as rg

    codes = [h["cc"] for h in rg.search([tuple(map(float, p)) for p in arr], mode=1, verbose=False)]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(codes))
    return codes


class CountryClassifier:
    """Zero-shot country probabilities from a CLIP model."""

    def __init__(self, clip_model, processor, codes: list[str], device: str = "cpu"):
        self.model = clip_model.eval()
        self.processor = processor
        self.codes = list(codes)
        self.device = device
        self._text = self._encode_countries()
        self._scale = self.model.logit_scale.exp()

    @classmethod
    def streetclip(cls, codes: list[str], device: str | None = None) -> "CountryClassifier":
        from transformers import CLIPModel, CLIPProcessor

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = CLIPModel.from_pretrained(STREETCLIP).to(device)
        return cls(model, CLIPProcessor.from_pretrained(STREETCLIP), codes, device)

    @torch.no_grad()
    def _encode_countries(self) -> torch.Tensor:
        feats = []
        for code in self.codes:
            texts = [p.format(country_label(code)) for p in PROMPTS]
            tok = self.processor.tokenizer(texts, padding=True, return_tensors="pt").to(self.device)
            t = F.normalize(_features(self.model.get_text_features(**tok)), dim=-1)
            feats.append(F.normalize(t.mean(0), dim=-1))
        return torch.stack(feats)

    @torch.no_grad()
    def probs_from_features(self, image_feats: torch.Tensor) -> torch.Tensor:
        """Country probabilities (N x countries) from CLIP image features."""
        f = F.normalize(image_feats, dim=-1)
        return (self._scale * f @ self._text.t()).softmax(dim=-1)

    @torch.no_grad()
    def predict(self, images) -> torch.Tensor:
        px = self.processor(images=[im.convert("RGB") for im in images], return_tensors="pt")
        feats = _features(self.model.get_image_features(pixel_values=px["pixel_values"].to(self.device)))
        return self.probs_from_features(feats)


def _features(out) -> torch.Tensor:
    """transformers 5 returns a model output object, 4.x returns a tensor."""
    if isinstance(out, torch.Tensor):
        return out
    return out.pooler_output


def country_index(codes: list[str], gallery_codes: list[str]) -> np.ndarray:
    """For each gallery point, the column of its country in the classifier output."""
    pos = {c: i for i, c in enumerate(codes)}
    return np.array([pos[c] for c in gallery_codes])
