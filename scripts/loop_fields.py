"""Fields from the new models, for any (photos, points) array.

Region classifier (loop_cells.py): cell_<km>, cell_cc. Zero-shot (loop_text.py + loop_feats.py), m = gopt, so400m,
streetclip: zc_<m> (country), zp_<m>_<km> (smoothed city probability), zpcc_<m> (country mass of the city probabilities).
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch
import loop_score as S
import loop_idea1 as I

D = S.ROOT / "data/loop"
TEXT_SCALE = {"gopt": 120.0, "so400m": 120.0, "streetclip": 100.0, "meta": 100.0}

@lru_cache(None)
def feats(name, m, view="full"):
    return np.concatenate([np.load(f) for f in sorted((D / f"feats_{name}/{m}_{view}").glob("[0-9]*[0-9].npy"))])

@lru_cache(None)
def text(m):
    """(places (P, d), countries (C, d)), prompts averaged."""
    t = np.concatenate([np.load(f) for f in sorted((D / f"text_{m}").glob("[0-9]*[0-9].npy"))]); n = len(np.load(D / "places.npz")["n"])
    nrm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True); c = t[2 * n:]
    return nrm(t[:2 * n].reshape(n, 2, -1).mean(1)), nrm(c.reshape(-1, 5, c.shape[1]).mean(1))

def lsm(x): x = x - x.max(1, keepdims=True); return x - np.log(np.exp(x).sum(1, keepdims=True))

@lru_cache(None)
def country_lp(name, m): return lsm(TEXT_SCALE[m] * feats(name, m) @ text(m)[1].T)

@lru_cache(None)
def place_lp(name, m, prior=0.3):
    n = np.load(D / "places.npz")["n"]; return lsm(TEXT_SCALE[m] * feats(name, m) @ text(m)[0].T + prior * np.log(n))

@lru_cache(None)
def cell_lp(name): return np.load(D / f"cellp_{name}.npz")["lp"]

def smooth(points_v, src_v, logw, km, top=400):
    """log(1e-4 + sum_j w_j exp(-d(point, j) / km)) over each photo's `top` heaviest sources."""
    o = []
    for i in range(0, len(points_v), 32):
        w, j = torch.topk(torch.tensor(np.exp(logw[i:i+32]), dtype=torch.float32), min(top, logw.shape[1]), 1)
        d = 12742 * torch.asin(torch.cdist(points_v[i:i+32], src_v[j], compute_mode="donot_use_mm_for_euclid_dist").clamp(max=2) / 2)
        o.append(torch.log(torch.einsum("nij,nj->ni", torch.exp(-d / km), w) + 1e-4))
    return torch.cat(o).numpy()

def by_country(lp, cc, floor=1e-4):
    p = np.c_[np.exp(lp), np.zeros(len(lp))]; return np.log(np.take_along_axis(p, np.where(cc < 0, lp.shape[1], cc), 1) + floor)

def mass(lp, src_cc, nc):
    o = np.zeros((len(lp), nc)); np.add.at(o.T, src_cc, np.exp(lp).T); return np.log(o + 1e-9)

@lru_cache(None)
def source_cc(kind):
    import reverse_geocoder as rg
    codes = {c: i for i, c in enumerate(np.load(D / "base_dev.npz")["codes"])}
    ll = np.load(D / "cells.npz")["rep"][:, 0] if kind == "cell" else np.load(D / "places.npz")["ll"]
    return np.array([codes.get(h["cc"], len(codes)) for h in rg.search([tuple(map(float, x)) for x in ll], mode=1, verbose=False)])

def make(name, f, pts="pts"):
    p = np.load(D / f"{pts}_{name}.npz"); v = torch.tensor(I.dist_matrix(p["ll"])); nc = len(np.load(D / "base_dev.npz")["codes"]); k = f.split("_")
    if f == "cell_cc": return by_country(mass(cell_lp(name), source_cc("cell"), nc + 1)[:, :nc], p["cc"])
    if k[0] == "cell": return smooth(v, torch.tensor(np.load(D / "cells.npz")["cen"]), cell_lp(name), float(k[1]))
    if k[0] == "zc": return by_country(country_lp(name, k[1]), p["cc"])
    if k[0] == "zpcc": return by_country(mass(place_lp(name, k[1]), source_cc("place"), nc + 1)[:, :nc], p["cc"])
    if k[0] == "zp": return smooth(v, torch.tensor(I.dist_matrix(np.load(D / "places.npz")["ll"].astype(np.float32))), place_lp(name, k[1]), float(k[2]))
    raise KeyError(f)
