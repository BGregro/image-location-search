"""BASELINE of the improvement loop: today's mp16 reranker, retrained on DEV only.

    python scripts/loop_baseline.py      # data/loop/preds/baseline.npz
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import eval_mp16_rerank as R
import loop_score as S


def fit_predict(train, test) -> np.ndarray:
    lr = R.fit_lr(train)
    return np.array([p["cands"][i] for p, i in zip(test, R.model_picks(test, lr))])


def out_of_fold(photos, ids, seed) -> np.ndarray:
    f, out = S.folds(ids, seed), np.zeros((len(photos), 2))
    for k in range(S.FOLDS):
        te = np.flatnonzero(f == k)
        out[te] = fit_predict([photos[i] for i in np.flatnonzero(f != k)], [photos[i] for i in te])
    return out


def main() -> None:
    R.NEIGHBOURS = "mp16_neighbours_compact512.jsonl"
    sets = {}
    for name, d in S.SETS.items():
        ds = R.prepare(Path("data") / d)
        at = {str(i): n for n, i in enumerate(ds["labels"].id)}
        ids = S.dev_ids() if name == "dev" else list(at)
        sets[name] = ([ds["photos"][at[i]] for i in ids], ids)
    dev, ids = sets["dev"]
    S.PREDS.mkdir(parents=True, exist_ok=True)
    np.savez(S.PREDS / "baseline.npz", dev0=out_of_fold(dev, ids, 0), dev1=out_of_fold(dev, ids, 1),
             osv=fit_predict(dev, sets["osv"][0]), im2gps=fit_predict(dev, sets["im2gps"][0]))


if __name__ == "__main__":
    main()
