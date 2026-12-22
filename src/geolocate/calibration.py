"""Turn the fused evidence share into an honest confidence.

`same_place.fuse` reports how much of the evidence lies within 25 km of the
guess. That is not the chance of being right: on im2gps3k photos it said 55%
where 33-37% of the guesses were within 25 km, and the gap was widest for
photos with a large part masked. This module maps the share, and the part of
the photo hidden by person masks, to the measured chance of being within 25 km.

A logistic curve with three numbers, fitted by scripts/eval_confidence.py on
600 im2gps3k photos with people (masked and unmasked, alone and in groups);
tables: results/clue_rerank/summary.md. It changes the confidence only, never
the guess.
"""

from __future__ import annotations

import math

SHARE_COEF = 0.620
MASKED_COEF = -1.360
INTERCEPT = -0.977
CLIP = 1e-3  # shares of exactly 0 or 1 have no finite log-odds


def logit(share: float) -> float:
    s = min(max(float(share), CLIP), 1 - CLIP)
    return math.log(s / (1 - s))


def calibrate(share: float, masked_fraction: float = 0.0) -> float:
    """Chance that the guess is within 25 km, from the evidence share and the
    masked part of the photo (0..1; the mean over the photos of a group)."""
    z = SHARE_COEF * logit(share) + MASKED_COEF * min(max(float(masked_fraction), 0.0), 1.0) + INTERCEPT
    return 1 / (1 + math.exp(-z))
