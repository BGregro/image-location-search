"""Simpler pooling (round 16): field weights that may not be negative, and fewer sources.

    python scripts/loop_prune.py try
    python scripts/loop_prune.py final VARIANT NAME BEST
"""
from __future__ import annotations
import sys
import numpy as np
import torch
import loop_score as S
import loop_idea1 as I
import loop_nll as N
import loop_gate as G
from loop_locked import STEPS

class Pos(N.Net):
    """beta >= 0: a source can only speak for a place, never against it."""
    def prob(self, d, idx):
        with torch.no_grad(): self.beta.clamp_(min=0)  # projected after every step
        return super().prob(d, idx)

s0, f0 = STEPS["idea13"]; cut = lambda bad: ([s for s in s0 if not any(b in s for b in bad)], [f for f in f0 if not any(b in f for b in bad)])
V = {"pos": (Pos, (s0, f0)), "strong": (N.Net, cut(("streetclip", "gopt"))), "strongpos": (Pos, cut(("streetclip", "gopt"))),
     "pos_nocc": (Pos, (s0, [f for f in f0 if not f.startswith(("zpcc", "zc", "cell_cc"))])), "pos_short": (Pos, (s0, [f for f in f0 if "streetclip" not in f and "gopt" not in f]))}

if __name__ == "__main__":
    t = np.load(N.D / "base_dev.npz")["truth"]
    if sys.argv[1] == "try":
        ref = np.load(S.PREDS / "idea13.npz")["dev0"]; r = S.points(S.km(ref, t))
        for tag, (c, sf) in V.items():
            d = N.load("dev", *sf); p, l = G.cv(d, I.utility(d["v"], d["v"]), 0, c, "prune_" + tag); s = S.points(S.km(p, t)); print(f"{tag:12} {len(sf[1])} fields {s.mean():.1f} ({(s-r).mean():+.1f}, from {S.boot(s-r)[0]:+.0f})  loss {l.mean():.4f}  <=25 km {(S.km(p, t)<=25).mean():.1%}", flush=True)
    else:
        c, sf = V[sys.argv[2]]; d = N.load("dev", *sf); K = I.utility(d["v"], d["v"]); out = {f"dev{s}": G.cv(d, K, s, c, "prune_" + sys.argv[2])[0] for s in (0, 1)}; ms = G.bag(d, np.flatnonzero(~d["street"]), c)
        (N.D / "runs" / sys.argv[3]).mkdir(exist_ok=True); torch.save([m.state_dict() for m in ms], N.D / "runs" / sys.argv[3] / "model.pt")
        for g in ("osv", "im2gps"): e = N.load(g, *sf); n = np.arange(len(e["ids"])); out[g] = I.with_auto_streets(g, e, e["ll"][n, N.pick(ms, e, n)])
        np.savez(S.PREDS / f"{sys.argv[3]}.npz", **out); S.compare(sys.argv[3], sys.argv[4])
