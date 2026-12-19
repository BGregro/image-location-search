"""MegaLoc: a visual place recognition model, for exact-place matching in zoom.

The street lookup's SigLIP2 embedding is trained to tell regions apart. MegaLoc
(Berton & Masone, CVPR 2025 Workshops, MIT license) is trained to recognise
the *same place* across photos, which is what the zoom-in step asks when it
compares the input photo with Mapillary photos near a guess.

Weights and model code come from https://huggingface.co/gberton/MegaLoc via
huggingface_hub (cached like the other models), pinned to the revision whose
megaloc_model.py was reviewed: plain PyTorch, no network or file access.
Output: 8448-d L2-normalised vectors; cosine similarity is a dot product.
"""

from __future__ import annotations

import importlib.util

import numpy as np

REPO = "gberton/MegaLoc"
REVISION = "a0f34722c4297ff787e022433799250180860af7"
SIZE = 322  # input resolution used in the paper's evaluation
DIM = 8448
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class MegaLocEmbedder:
    def __init__(self, threads: int | None = None):
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        code = hf_hub_download(REPO, "megaloc_model.py", revision=REVISION)
        weights = hf_hub_download(REPO, "model.safetensors", revision=REVISION)
        spec = importlib.util.spec_from_file_location("megaloc_model", code)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.model = mod.MegaLoc()
        self.model.load_state_dict(load_file(weights))
        self.model.eval()
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch

    def preprocess(self, im):
        import torchvision.transforms.functional as tfm

        t = tfm.to_tensor(im.convert("RGB"))
        t = tfm.normalize(t, MEAN, STD)
        return tfm.resize(t, [SIZE, SIZE], antialias=True)

    def embed(self, images, batch: int = 8) -> np.ndarray:
        """(n, 8448) float32 L2-normalised descriptors."""
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(images), batch):
                x = self.torch.stack([self.preprocess(im) for im in images[i : i + batch]])
                out.append(self.model(x).float().numpy())
        return np.concatenate(out) if out else np.zeros((0, DIM), dtype=np.float32)
