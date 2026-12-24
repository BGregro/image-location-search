"""Idea 1: pooled map + expected-score decision. ~20 numbers, trained to maximise the (softened) GeoGuessr score."""
from __future__ import annotations
import sys
import numpy as np
import torch
import loop_score as S
from loop_map import dist_matrix

torch.set_num_threads(4)

def load(name, tag="pts"):
    p, z = np.load(S.ROOT / f"data/loop/{tag}_{name}.npz"), np.load(S.ROOT / f"data/loop/base_{name}.npz")
    v = torch.tensor(dist_matrix(p["ll"]))
    cp = np.take_along_axis(np.c_[z["country_p"], np.zeros(len(v))], np.where(p["cc"] < 0, z["country_p"].shape[1], p["cc"]), 1)
    t = torch.tensor(dist_matrix(z["truth"].astype(np.float32)[:, None]))
    rp = np.clip(z["street_p"], 1e-4, 1 - 1e-4); top = z["mp_sims"][:, 0]
    g = z["top_p"][:, 0]
    photo = np.c_[np.ones(len(v)), (top - 2.4) / 0.25, np.log(rp / (1 - rp)) / 4, (np.log(g) + 5) / 2, (z["mp_sims"][:, :10].mean(1) - 2.3) / 0.25, np.log(z["country_p"].max(1))]
    return {"v": v, "ll": p["ll"], "raw": torch.tensor(p["raw"]), "mass": torch.tensor(p["mass"]), "lcp": torch.tensor(np.log(cp + 1e-4), dtype=torch.float32),
            "src": p["src"], "photo": torch.tensor(photo, dtype=torch.float32), "ts": utility(v, t)[..., 0], "street": z["street_p"] >= float(z["threshold"]), "ids": list(z["ids"])}

def utility(a, b):
    """GeoGuessr score between points given as unit vectors."""
    c = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist").clamp(max=2)
    return 5000 * torch.exp(-2 * 6371.0088 * torch.asin(c / 2) / 1492.7)

INIT = dict(geo=[1.0, 1.0, 1.5], mp=[20., .5], st=[50., .5])

class Map(torch.nn.Module):
    def __init__(self, nphoto):
        super().__init__()
        P = torch.nn.Parameter
        self.geo, self.mp, self.st = (P(torch.tensor(INIT[k]).log()) for k in ("geo", "mp", "st"))
        w = torch.zeros(3, nphoto); w[2, 0] = -2.; self.w = P(w)
    def prob(self, d, idx):
        raw, lcp, src = d["raw"][idx], d["lcp"][idx], d["src"]
        G, M, T = (np.flatnonzero(src == k) for k in range(3))
        g, m, s = self.geo.exp(), self.mp.exp(), self.st.exp()
        pg = torch.softmax(g[0] * raw[:, G] + g[1] * d["mass"][idx][:, G] + g[2] * lcp[:, G], 1)
        pm = torch.softmax(m[0] * raw[:, M] + m[1] * lcp[:, M], 1)
        ps = torch.softmax(s[0] * raw[:, T] + s[1] * lcp[:, T], 1)
        w = torch.softmax(d["photo"][idx] @ self.w.T, 1)
        return torch.cat([w[:, :1] * pg, w[:, 1:2] * pm, w[:, 2:] * ps], 1)
    def forward(self, d, idx, K):
        return torch.einsum("nij,nj->ni", K, self.prob(d, idx))

def fit(d, K, idx, steps=250, seed=0):
    torch.manual_seed(seed); m = Map(d["photo"].shape[1]); opt = torch.optim.Adam(m.parameters(), 0.04); rng = np.random.default_rng(seed)
    for t in range(steps):
        b = rng.choice(idx, 256, replace=False)
        U = m(d, b, K[b]); T = 150.0 if t < steps // 2 else 60.0
        loss = -(torch.softmax(U / T, 1) * d["ts"][b]).sum(1).mean() / 1000 + 0.003 * (m.w[:, 1:] ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        for gr in opt.param_groups: gr["lr"] = 0.04 * (1 - t / steps) + 0.002
    return m

def pick(m, d, K, idx):
    with torch.no_grad(): return np.concatenate([m(d, b, K[b]).argmax(1).numpy() for b in np.array_split(idx, max(1, len(idx) // 256))])

def with_auto_streets(name, d, pred):
    """Photos the router calls street photos keep today's guess."""
    base = np.load(S.PREDS / "baseline.npz")[name]
    return np.where(d["street"][:, None], base, pred)

def main(name="idea1"):
    d = load("dev"); K = utility(d["v"], d["v"]); ev = ~d["street"]; out = {}
    for seed in (0, 1):
        f = S.folds(d["ids"], seed); p = np.zeros((len(f), 2)); tr = []
        for k in range(S.FOLDS):
            a, b = np.flatnonzero((f != k) & ev), np.flatnonzero(f == k)
            m = fit(d, K, a); p[b] = d["ll"][b, pick(m, d, K, b)]; ai = pick(m, d, K, a); tr.append(d["ts"][a, ai].mean().item())
        out[f"dev{seed}"] = with_auto_streets(f"dev{seed}", d, p); print("train score", np.mean(tr), flush=True)
    m = fit(d, K, np.flatnonzero(ev)); print({k: np.round(v.detach().exp().numpy() if k != "w" else v.detach().numpy(), 2).tolist() for k, v in m.named_parameters()})
    for g in ("osv", "im2gps"):
        e = load(g); Ke = utility(e["v"], e["v"]); out[g] = with_auto_streets(g, e, e["ll"][np.arange(len(e["ids"])), pick(m, e, Ke, np.arange(len(e["ids"])))])
    np.savez(S.PREDS / f"{name}.npz", **out); S.compare(name, "baseline")

if __name__ == "__main__": main(*sys.argv[1:])
