"""Map with any number of sources: extra candidate points as well as fields.

Extra sources add their own points to idea 1's 360: "cell" = the representative places of the region classifier's top
cells, "zp_<m>" = the zero-shot top cities of model m. Each gets its own expert (scale, country factor) and mixture weight.
Every point of every source is also scored by the fields (loop_mix.py).
"""
from __future__ import annotations
import sys
import numpy as np
import torch
import loop_score as S
import loop_idea1 as I
import loop_mix as M
import loop_fields as F

D = S.ROOT / "data/loop"

def extra_points(name, s):
    if s == "cell":
        C = np.load(D / "cells.npz"); lp = F.cell_lp(name); top = np.argsort(-lp, 1)[:, :40]
        ll = C["rep"][top][:, :, :2].reshape(len(lp), -1, 2); sh = np.log(C["share"][top][:, :, :2] + 1e-6)
        return ll, (np.take_along_axis(lp, top, 1)[:, :, None] + sh).reshape(len(lp), -1)
    lp = F.place_lp(name, s[3:]); top = np.argsort(-lp, 1)[:, :40]
    return np.load(D / "places.npz")["ll"][top], np.take_along_axis(lp, top, 1)

def build(name, sources):
    """data/loop/pts+<sources>_<set>.npz: idea 1's points followed by those of the extra sources."""
    tag = "pts+" + "+".join(sources) if sources else "pts"; f = D / f"{tag}_{name}.npz"
    if f.exists(): return tag
    import reverse_geocoder as rg
    p = dict(np.load(D / f"pts_{name}.npz")); codes = {c: i for i, c in enumerate(np.load(D / f"base_{name}.npz")["codes"])}
    for k, s in enumerate(sources):
        ll, raw = extra_points(name, s); n = ll.shape[1]
        cc = np.array([codes.get(h["cc"], -1) for h in rg.search([tuple(map(float, x)) for x in ll.reshape(-1, 2)], mode=1, verbose=False)], np.int32).reshape(len(ll), n)
        p = {"ll": np.concatenate([p["ll"], ll.astype(np.float32)], 1), "raw": np.concatenate([p["raw"], raw.astype(np.float32)], 1), "mass": np.pad(p["mass"], ((0, 0), (0, n))),
             "src": np.r_[p["src"], np.full(n, 3 + k)].astype(np.int8), "cc": np.concatenate([p["cc"], cc], 1)}
    np.savez(f, **p); return tag

def field(name, tag, f):
    p = D / f"fields_{name}" / tag; p.mkdir(parents=True, exist_ok=True); q = p / f"{f}.npy"
    if not q.exists():
        if f in M.KDE:
            for k, x in M.kde_fields(name, tag).items(): np.save(p / f"{k}.npy", x.astype(np.float32))
        else: np.save(q, F.make(name, f, tag).astype(np.float32))
    return np.load(q)

def load(name, sources, fields):
    tag = build(name, sources); d = I.load(name, tag); x = np.stack([field(name, tag, f) for f in fields], -1)
    d["fields"] = torch.tensor(x - x.max(1, keepdims=True)); d["nx"] = len(sources); return d

class Src(I.Map):
    def __init__(self, nphoto, nf, nx):
        super().__init__(nphoto); Q = torch.nn.Parameter
        self.x = Q(torch.tensor([[1.0, 0.5]] * nx).reshape(nx, 2).log()); self.wx = Q(torch.cat([torch.full((nx, 1), -1.0), torch.zeros(nx, nphoto - 1)], 1))
        self.beta = Q(torch.zeros(nf)); self.temp = Q(torch.zeros(1))
    def prob(self, d, idx):
        raw, lcp, src = d["raw"][idx], d["lcp"][idx], d["src"]; g, m, s = self.geo.exp(), self.mp.exp(), self.st.exp()
        j = [np.flatnonzero(src == k) for k in range(3 + len(self.x))]
        e = [g[0] * raw[:, j[0]] + g[1] * d["mass"][idx][:, j[0]] + g[2] * lcp[:, j[0]], m[0] * raw[:, j[1]] + m[1] * lcp[:, j[1]], s[0] * raw[:, j[2]] + s[1] * lcp[:, j[2]]]
        e += [x.exp()[0] * raw[:, k] + x.exp()[1] * lcp[:, k] for x, k in zip(self.x, j[3:])]
        w = torch.log_softmax(d["photo"][idx] @ torch.cat([self.w, self.wx]).T, 1)
        q = torch.cat([w[:, i:i+1] + torch.log_softmax(a, 1) for i, a in enumerate(e)], 1).clamp(min=-20)
        return torch.softmax(q * self.temp.exp() + (d["fields"][idx] * self.beta).sum(-1), 1)

class Bag(torch.nn.Module):
    """Mean map of several fits, each on 80% of the training photographers."""
    def __init__(self, ms): super().__init__(); self.ms = torch.nn.ModuleList(ms)
    def forward(self, d, idx, K): return torch.einsum("nij,nj->ni", K, torch.stack([m.prob(d, idx) for m in self.ms]).mean(0))

def fit(d, K, idx, bag=5, **kw):
    au = np.array([S.author(i) for i in d["ids"]])[idx]; ms = []
    for s in range(bag):
        r = np.random.default_rng(1000 + s); names = np.unique(au); keep = r.permutation(names)[:int(0.8 * len(names))]
        ms.append(fit1(d, K, idx[np.isin(au, keep)] if bag > 1 else idx, seed=s, **kw))
    return Bag(ms)

def fit1(d, K, idx, steps=300, seed=0, l2=0.002, lr=0.04):
    torch.manual_seed(seed); m = Src(d["photo"].shape[1], d["fields"].shape[-1], d["nx"]); opt = torch.optim.Adam(m.parameters(), lr); rng = np.random.default_rng(seed)
    for t in range(steps):
        b = rng.choice(idx, 256, replace=False); U = m(d, b, K[b]); T = 150.0 if t < steps // 2 else 60.0
        loss = -(torch.softmax(U / T, 1) * d["ts"][b]).sum(1).mean() / 1000 + 0.003 * ((m.w[:, 1:] ** 2).sum() + (m.wx[:, 1:] ** 2).sum()) + l2 * (m.beta ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        for g in opt.param_groups: g["lr"] = lr * (1 - t / steps) + 0.002
    return m

def run(name, sources, fields, best, l2=0.002, seeds=(0, 1), guards=True, bag=5):
    """Every fold's picks are saved as they come (data/loop/runs/<name>/), so a stopped run resumes."""
    d = load("dev", sources, fields); K = I.utility(d["v"], d["v"]); ev = ~d["street"]; out = {}; t = np.load(D / "base_dev.npz")["truth"]
    R = D / "runs" / name; R.mkdir(parents=True, exist_ok=True); sig = repr((sources, fields, l2, bag)); (R / "config.txt").exists() or (R / "config.txt").write_text(sig)
    assert (R / "config.txt").read_text() == sig, "same name, other settings"
    for seed in seeds:
        f = S.folds(d["ids"], seed); p = np.zeros((len(f), 2))
        for k in range(S.FOLDS):
            b = np.flatnonzero(f == k); q = R / f"{seed}_{k}.npy"
            if not q.exists(): np.save(q, d["ll"][b, I.pick(fit(d, K, np.flatnonzero((f != k) & ev), l2=l2, bag=bag), d, K, b)])
            p[b] = np.load(q)
        out[f"dev{seed}"] = I.with_auto_streets(f"dev{seed}", d, p); print(name, f"seed {seed}: {S.points(S.km(out[f'dev{seed}'], t)).mean():.1f}", flush=True)
    if not guards: return out
    m = fit(d, K, np.flatnonzero(ev), l2=l2, bag=bag); torch.save(m.state_dict(), R / "model.pt")
    for g in ("osv", "im2gps"):
        e = load(g, sources, fields); Ke = I.utility(e["v"], e["v"]); n = np.arange(len(e["ids"])); out[g] = I.with_auto_streets(g, e, e["ll"][n, I.pick(m, e, Ke, n)])
    np.savez(S.PREDS / f"{name}.npz", **out); r = lambda k: np.round(torch.stack([getattr(x, k).detach() for x in m.ms]).mean(0).numpy(), 2).tolist()
    print("beta", dict(zip(fields, r("beta"))), "x", r("x"), "w", r("w"), "wx", r("wx"), "temp", r("temp")); return S.compare(name, best)

if __name__ == "__main__":  # NAME SOURCES FIELDS BEST, comma separated lists ("-" = none)
    sp = lambda x: [] if x == "-" else x.split(","); run(sys.argv[1], sp(sys.argv[2]), sp(sys.argv[3]), sys.argv[4])
