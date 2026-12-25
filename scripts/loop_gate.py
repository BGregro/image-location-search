"""Pooling whose weights depend on how sure the models are about the photo (round 14).

    python scripts/loop_gate.py try            # variants on fold seed 0: points and out-of-fold likelihood loss
    python scripts/loop_gate.py final VARIANT NAME BEST
Confidences: the highest smoothed probability (200 km) and country mass of the strong models, standardised on DEV.
conf = confidences join the photo features that set each source's share; temp = and set the sharpness of the whole map;
beta = and move the field weights (small, penalised).
"""
from __future__ import annotations
import sys
import numpy as np
import torch
import loop_score as S
import loop_idea1 as I
import loop_nll as N
import loop_src as R
from loop_locked import STEPS
CONF = ["zp_peg_200", "zp_giant_200", "zp_meta_200", "zpcc_peg", "zpcc_giant", "cell_200", "zp_pegsight_200"]

class Gate(N.Net):
    kind, l2b = "conf", 0.05
    def __init__(self, nphoto, nf, nx, hidden=0):
        super().__init__(nphoto, nf, nx); self.tg = torch.nn.Parameter(torch.zeros(nphoto - 1)); self.B = torch.nn.Parameter(torch.zeros(nphoto - 1, nf))
    def prob(self, d, idx):
        p = super().prob(d, idx); ph = d["photo"][idx][:, 1:]
        if self.kind == "conf": return p
        lp = torch.log(p + 1e-12)
        if "beta" in self.kind: lp = lp + (d["fields"][idx] * (ph @ self.B)[:, None]).sum(-1)
        if "temp" in self.kind: lp = lp * torch.exp((ph @ self.tg).clamp(-1.5, 1.5))[:, None]
        return torch.softmax(lp, 1)

def load(name, sources, fields):
    d = N.load(name, sources, fields); tag = R.build(name, sources); c = lambda s: np.stack([R.field(s, tag, f).max(1) for f in CONF], 1)
    a = c("dev"); d["photo"] = torch.cat([d["photo"], torch.tensor((c(name) - a.mean(0)) / a.std(0), dtype=torch.float32)], 1); return d

def fit(d, idx, seed, cls, steps=400, l2=0.002, lr=0.03):
    torch.manual_seed(seed); m = cls(d["photo"].shape[1], d["fields"].shape[-1], d["nx"]); opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=0.0); rng = np.random.default_rng(seed)
    for t in range(steps):
        b = rng.choice(idx, 256, replace=False); loss = nll(m.prob(d, b), d["km"][b]).mean() + 0.003 * ((m.w[:, 1:] ** 2).sum() + (m.wx[:, 1:] ** 2).sum()) + l2 * (m.beta ** 2).sum()
        if hasattr(m, "tg"): loss = loss + 0.02 * (m.tg ** 2).sum() + m.l2b * (m.B ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        for q in opt.param_groups: q["lr"] = lr * (1 - t / steps) + 0.001
    return m.eval()

def nll(p, km): return sum(-torch.log((p * torch.exp(-km / h)).sum(1) + 1e-5) for h in N.H) / len(N.H)

def bag(d, idx, cls, n=5, **kw):
    au = np.array([S.author(i) for i in d["ids"]])[idx]; u = np.unique(au)
    return [fit(d, idx[np.isin(au, np.random.default_rng(1000 + s).permutation(u)[:int(0.8 * len(u))])], s, cls, **kw) for s in range(n)]

def cv(d, K, seed, cls, run, **kw):
    """Out-of-fold picks and losses; every fold is saved, so a stopped run resumes."""
    f = S.folds(d["ids"], seed); ev = ~d["street"]; p, l = np.zeros((len(f), 2)), np.zeros(len(f)); r = N.D / "runs" / run; r.mkdir(parents=True, exist_ok=True)
    for k in range(S.FOLDS):
        b = np.flatnonzero(f == k); q = r / f"{seed}_{k}.npz"
        if not q.exists():
            ms = bag(d, np.flatnonzero((f != k) & ev), cls, **kw)
            with torch.no_grad(): pr = torch.stack([m.prob(d, b) for m in ms]).mean(0)
            np.savez(q, p=d["ll"][b, N.pick(ms, d, b, K)], l=nll(pr, d["km"][b]).numpy())
        z = np.load(q); p[b], l[b] = z["p"], z["l"]
    return I.with_auto_streets(f"dev{seed}", d, p), l

def variant(kind, l2b=0.05): return type("G", (Gate,), {"kind": kind, "l2b": l2b})
SRC = STEPS["idea13"]
if __name__ == "__main__":
    t = np.load(N.D / "base_dev.npz")["truth"]
    if sys.argv[1] == "try":
        d0 = N.load("dev", *SRC); d1 = load("dev", *SRC); K = I.utility(d0["v"], d0["v"]); ref = None
        for tag, d, c, kw in [("plain", d0, N.Net, {}), ("plain_l2x4", d0, N.Net, {"l2": 0.008}), ("plain_l2/4", d0, N.Net, {"l2": 0.0005}), ("conf", d1, variant("conf"), {}), ("temp", d1, variant("temp"), {}), ("tempbeta", d1, variant("tempbeta"), {}), ("tempbeta_tight", d1, variant("tempbeta", 0.3), {})]:
            p, l = cv(d, K, 0, c, "gate_" + tag.replace("/", "d"), **kw); s = S.points(S.km(p, t)); ref = (s, l) if ref is None else ref
            print(f"{tag:16} {s.mean():.1f} ({(s-ref[0]).mean():+.1f}, from {S.boot(s-ref[0])[0]:+.0f})  loss {l.mean():.4f} ({(l-ref[1]).mean():+.4f}, to {S.boot(l-ref[1])[1]:+.4f})", flush=True)
    else:
        c = variant(sys.argv[2]); d = load("dev", *SRC); K = I.utility(d["v"], d["v"]); out = {f"dev{s}": cv(d, K, s, c, "gate_" + sys.argv[2])[0] for s in (0, 1)}; ms = bag(d, np.flatnonzero(~d["street"]), c)
        for g in ("osv", "im2gps"): e = load(g, *SRC); n = np.arange(len(e["ids"])); out[g] = I.with_auto_streets(g, e, e["ll"][n, N.pick(ms, e, n)])
        np.savez(S.PREDS / f"{sys.argv[3]}.npz", **out); S.compare(sys.argv[3], sys.argv[4])
