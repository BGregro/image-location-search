"""Train the tiny classifier that decides: street-level photo, or everyday photo?

The street-photo lookup (retrieval) is far better on street-level photos, but
GeoCLIP + StreetCLIP is better on ordinary photos (landmarks, nature, people).
So `--method auto` first asks this classifier which kind of photo it is.

Training data, both disjoint from every test set we report on:
- street:   the OSV-5M tuning sample (data/osv5m_tune, seed 1)
- everyday: the Im2GPS "2k random" photos (data/im2gps_2k), a different set
            from the 237 Im2GPS test photos

Features: the SigLIP2 so400m image features the lookup computes anyway, so
the router costs nothing extra at run time. Model: logistic regression.

    python scripts/train_router.py   # writes src/geolocate/router.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from geolocate.retrieval import RetrievalLocator


def features(loc: RetrievalLocator, paths: list[Path], batch: int = 16) -> np.ndarray:
    out = []
    for i in tqdm(range(0, len(paths), batch), desc="features"):
        ims = [Image.open(p) for p in paths[i : i + batch]]
        out.append(loc.pooled(ims).numpy())
        for im in ims:
            im.close()
    return np.concatenate(out)


def fit(x: np.ndarray, y: np.ndarray, l2: float = 1e-3, steps: int = 2000) -> tuple[np.ndarray, float]:
    xt, yt = torch.tensor(x), torch.tensor(y, dtype=torch.float32)
    # Balance the two classes, so the 4:1 photo count doesn't bias the decision.
    pos_weight = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1))
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt, pos_weight=pos_weight) + l2 * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--street", default="data/osv5m_tune/images")
    ap.add_argument("--everyday", default="data/im2gps_2k/images")
    ap.add_argument("--out", default="src/geolocate/router.npz")
    args = ap.parse_args()

    street = sorted(Path(args.street).glob("*.jpg"))
    everyday = sorted(Path(args.everyday).glob("*.jpg"))
    loc = RetrievalLocator(towers=("so400m256",))
    x = np.concatenate([features(loc, street), features(loc, everyday)]).astype(np.float32)
    y = np.array([1] * len(street) + [0] * len(everyday), dtype=np.float32)

    # 5-fold cross-validation, just to report how reliable the router is.
    rng = np.random.default_rng(0)
    fold = rng.integers(0, 5, len(y))
    correct = 0
    for k in range(5):
        w, b = fit(x[fold != k], y[fold != k])
        correct += int((((x[fold == k] @ w + b) > 0) == (y[fold == k] == 1)).sum())
    print(f"cross-validated accuracy: {correct / len(y):.1%} ({len(street)} street, {len(everyday)} everyday)")

    w, b = fit(x, y)
    np.savez(args.out, w=w.astype(np.float32), b=np.float32(b))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
