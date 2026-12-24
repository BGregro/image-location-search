"""Pooled map, second version: every source also scores every candidate point ("fields").

    P(point) ~ mixture of the sources' own points  x  product over fields f of exp(beta_f * f(point))
    guess    = point with the highest expected GeoGuessr score

A field is a (photos, points) array, standardised per photo: a source's smoothed density around the
point, or a classifier's log probability for the point's country or cell. Fields are cached in
data/loop/fields_<set>/<name>.npy. Configurations are lists of field names (CONFIGS).
"""
from __future__ import annotations
import sys
import numpy as np
import torch
import loop_score as S
import loop_idea1 as I

D = S.ROOT / "data/loop"
KDE = ["geo_100", "geo_500", "mp_30", "mp_150", "mp_700", "st_100", "st_700", "prior_100"]
CONFIGS = {"kde": KDE}

def kde_fields(name, tag="pts"):
    """Log density of GeoCLIP's 1000 points, the 1000 MP16 neighbours and the street neighbours around each point."""
    z, p = np.load(D / f"base_{name}.npz"), np.load(D / f"{tag}_{name}.npz"); v = torch.tensor(I.dist_matrix(p["ll"]))
    src = {"geo": (z["gallery"][z["top_idx"]], np.log(z["top_p"] + 1e-12)), "mp": (z["mp_ll"], z["mp_sims"] * 14.0), "st": (z["nn_latlon"], z["nn_sims"] * 25.0)}
    out = {}
    for s, (ll, lg) in src.items():
        w = torch.softmax(torch.tensor(lg, dtype=torch.float32), 1); u = torch.tensor(I.dist_matrix(ll))
        for f in [k for k in KDE if k.startswith(s + "_")]:
            h = float(f.split("_")[1]); o = []
            for i in range(0, len(v), 32):
                d = 12742 * torch.asin(torch.cdist(v[i:i+32], u[i:i+32], compute_mode="donot_use_mm_for_euclid_dist").clamp(max=2) / 2)
                o.append(torch.log(torch.einsum("nij,nj->ni", torch.exp(-d / h), w[i:i+32]) + 1e-4))
            out[f] = torch.cat(o).numpy()
    from scipy.spatial import cKDTree
    from geolocate.mp16 import latlon_table
    a = latlon_table(); a = a[np.random.default_rng(0).permutation(len(a))[:400000]]; t = cKDTree(I.dist_matrix(a)); r = 2 * np.sin(100 / 6371 / 2)
    out["prior_100"] = np.log1p(t.query_ball_point(v.numpy().reshape(-1, 3), r, return_length=True)).reshape(p["ll"].shape[:2])
    return out

def field(name, f):
    p = D / f"fields_{name}"; p.mkdir(exist_ok=True)
    if not (p / f"{f}.npy").exists():
        if f in KDE:
            for k, x in kde_fields(name).items(): np.save(p / f"{k}.npy", x.astype(np.float32))
        else:
            import loop_fields; np.save(p / f"{f}.npy", loop_fields.make(name, f).astype(np.float32))
    return np.load(p / f"{f}.npy")

class Mix(I.Map):
    def __init__(self, nphoto, nf, beta0=0.0):
        super().__init__(nphoto); self.beta = torch.nn.Parameter(torch.full((nf,), beta0)); self.temp = torch.nn.Parameter(torch.zeros(1))
    def prob(self, d, idx):
        q = torch.log(super().prob(d, idx) + 1e-9)
        return torch.softmax(q * self.temp.exp() + (d["fields"][idx] * self.beta).sum(-1), 1)

def load(name, fields):
    d = I.load(name); F = np.stack([field(name, f) for f in fields], -1); d["fields"] = torch.tensor(F - F.max(1, keepdims=True)); return d

def fit(d, K, idx, steps=300, seed=0, l2=0.002, lr=0.04, cls=Mix):
    torch.manual_seed(seed); m = cls(d["photo"].shape[1], d["fields"].shape[-1]); opt = torch.optim.Adam(m.parameters(), lr); rng = np.random.default_rng(seed)
    for t in range(steps):
        b = rng.choice(idx, 256, replace=False); U = m(d, b, K[b]); T = 150.0 if t < steps // 2 else 60.0
        loss = -(torch.softmax(U / T, 1) * d["ts"][b]).sum(1).mean() / 1000 + 0.003 * (m.w[:, 1:] ** 2).sum() + l2 * (m.beta ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        for g in opt.param_groups: g["lr"] = lr * (1 - t / steps) + 0.002
    return m

def run(name, fields, best, l2=0.002, seeds=(0, 1)):
    d = load("dev", fields); K = I.utility(d["v"], d["v"]); ev = ~d["street"]; out = {}
    for seed in seeds:
        f = S.folds(d["ids"], seed); p = np.zeros((len(f), 2)); tr = []
        for k in range(S.FOLDS):
            a, b = np.flatnonzero((f != k) & ev), np.flatnonzero(f == k); m = fit(d, K, a, l2=l2)
            p[b] = d["ll"][b, I.pick(m, d, K, b)]; tr.append(d["ts"][a, I.pick(m, d, K, a)].mean().item())
        out[f"dev{seed}"] = I.with_auto_streets(f"dev{seed}", d, p); print(f"train score {np.mean(tr):.0f}", flush=True)
    m = fit(d, K, np.flatnonzero(ev), l2=l2)
    print("beta", dict(zip(fields, np.round(m.beta.detach().numpy(), 2).tolist())), "geo", np.round(m.geo.exp().tolist(), 2), "mp", np.round(m.mp.exp().tolist(), 2), "w0", np.round(m.w[:, 0].tolist(), 2), "temp", round(m.temp.exp().item(), 2))
    for g in ("osv", "im2gps"):
        e = load(g, fields); Ke = I.utility(e["v"], e["v"]); n = np.arange(len(e["ids"])); out[g] = I.with_auto_streets(g, e, e["ll"][n, I.pick(m, e, Ke, n)])
    np.savez(S.PREDS / f"{name}.npz", **out); return S.compare(name, best)

if __name__ == "__main__": run(sys.argv[1], CONFIGS[sys.argv[2]], sys.argv[3])
