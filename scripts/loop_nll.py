"""Map trained on the likelihood of the true place (smooth, fast), decision still by expected GeoGuessr score.

    loss = mean over scales h of -log sum_j P(j) exp(-d(j, truth) / h);  P from loop_src.Src, optionally plus a small MLP on the fields
"""
from __future__ import annotations
import sys, time
import numpy as np
import torch
import loop_score as S
import loop_idea1 as I
import loop_src as R

H = (50.0, 300.0, 1500.0); D = R.D

class Net(R.Src):
    def __init__(self, nphoto, nf, nx, hidden=0, drop=0.3):
        super().__init__(nphoto, nf, nx); self.mlp = None
        if hidden: self.mlp = torch.nn.Sequential(torch.nn.Linear(nf + 1 + nphoto - 1, hidden), torch.nn.GELU(), torch.nn.Dropout(drop), torch.nn.Linear(hidden, 1)); torch.nn.init.zeros_(self.mlp[3].weight)
    def prob(self, d, idx):
        p = super().prob(d, idx)
        if self.mlp is None: return p
        lp = torch.log(p + 1e-9); ph = d["photo"][idx][:, None, 1:].expand(-1, lp.shape[1], -1)
        return torch.softmax(lp + self.mlp(torch.cat([d["fields"][idx] / 3, (lp / 5)[..., None], ph], -1))[..., 0], 1)

def fit(d, idx, steps=400, seed=0, l2=0.002, lr=0.03, hidden=0, wd=0.02):
    torch.manual_seed(seed); m = Net(d["photo"].shape[1], d["fields"].shape[-1], d["nx"], hidden); rng = np.random.default_rng(seed)
    base = [p for n, p in m.named_parameters() if not n.startswith("mlp")]; g = [{"params": base, "weight_decay": 0.0, "k": 1.0}] + ([{"params": m.mlp.parameters(), "weight_decay": wd, "k": 0.1}] if hidden else [])
    opt = torch.optim.AdamW(g, lr); m.train()
    for t in range(steps):
        b = rng.choice(idx, 256, replace=False); p = m.prob(d, b); km = d["km"][b]
        loss = sum(-torch.log((p * torch.exp(-km / h)).sum(1) + 1e-5).mean() for h in H) / len(H) + 0.003 * ((m.w[:, 1:] ** 2).sum() + (m.wx[:, 1:] ** 2).sum()) + l2 * (m.beta ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        for q in opt.param_groups: q["lr"] = q["k"] * (lr * (1 - t / steps) + 0.001)
    return m.eval()

def load(name, sources, fields):
    d = R.load(name, sources, fields); d["km"] = -1492.7 * torch.log(d["ts"] / 5000); return d

def pick(ms, d, idx, K=None):
    o = []
    with torch.no_grad():
        for b in np.array_split(idx, max(1, len(idx) // 128)):
            p = torch.stack([m.prob(d, b) for m in ms]).mean(0); o.append(torch.einsum("nij,nj->ni", K[b] if K is not None else I.utility(d["v"][b], d["v"][b]), p).argmax(1).numpy())
    return np.concatenate(o)

def bagfit(d, idx, bag=5, **kw):
    au = np.array([S.author(i) for i in d["ids"]])[idx]; n = np.unique(au); r = lambda s: np.random.default_rng(1000 + s).permutation(n)[:int(0.8 * len(n))]
    return [fit(d, idx[np.isin(au, r(s))] if bag > 1 else idx, seed=s, **kw) for s in range(bag)]

def cv(d, K, seeds=(0, 1), run=None, **kw):
    """With `run`, every fold is saved in data/loop/runs/<run>/ and a stopped run resumes."""
    if run: (D / "runs" / run).mkdir(parents=True, exist_ok=True)
    ev = ~d["street"]; out = {}
    for seed in seeds:
        f = S.folds(d["ids"], seed); p = np.zeros((len(f), 2))
        for k in range(S.FOLDS):
            b = np.flatnonzero(f == k); q = D / "runs" / str(run) / f"{seed}_{k}.npy"
            if run and q.exists(): p[b] = np.load(q); continue
            p[b] = d["ll"][b, pick(bagfit(d, np.flatnonzero((f != k) & ev), **kw), d, b, K)]
            if run: np.save(q, p[b])
        out[f"dev{seed}"] = I.with_auto_streets(f"dev{seed}", d, p)
    return out

def show(tag, out, best="idea1"):
    t = np.load(D / "base_dev.npz")["truth"]; b = np.load(S.PREDS / f"{best}.npz"); s = [S.points(S.km(out[k], t)) for k in ("dev0", "dev1") if k in out]; q = [S.points(S.km(b[k], t)) for k in ("dev0", "dev1")]
    print(f"{tag:34}", " ".join(f"{x.mean():.1f} ({(x-y).mean():+.1f}, {S.boot(x-y)[0]:+.0f})" for x, y in zip(s, q)), flush=True)

def final(name, sources, fields, best, **kw):
    d = load("dev", sources, fields); K = I.utility(d["v"], d["v"]); out = cv(d, K, run=name, **kw); ms = bagfit(d, np.flatnonzero(~d["street"]), **kw)
    torch.save([m.state_dict() for m in ms], D / "runs" / name / "model.pt")
    for g in ("osv", "im2gps"):
        e = load(g, sources, fields); n = np.arange(len(e["ids"])); out[g] = I.with_auto_streets(g, e, e["ll"][n, pick(ms, e, n)])
    np.savez(S.PREDS / f"{name}.npz", **out); return S.compare(name, best)

if __name__ == "__main__":  # NAME SOURCES FIELDS BEST [HIDDEN]
    sp = lambda x: [] if x == "-" else x.split(","); final(sys.argv[1], sp(sys.argv[2]), sp(sys.argv[3]), sys.argv[4], hidden=int(sys.argv[5]) if len(sys.argv) > 5 else 0)
