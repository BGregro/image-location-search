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
TEXT_SCALE = {"gopt": 120.0, "so400m": 120.0, "streetclip": 100.0, "meta": 120.0, "giant": 120.0, "pel": 120.0, "peg": 120.0, "dfn": 120.0}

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

# Variants of a model: "metafine" adds the names of places2.npz; "sight" = named sights only, "joint" = cities and sights; "metav" averages the full photo and the two end squares; "metafinev" both.
def base_of(m): return m.replace("fine", "").replace("sight", "").replace("joint", "").replace("scene", "").replace("native", "").removesuffix("v") if m.startswith(("meta", "giant", "pe")) else m
def views_of(m): return ("full", "a", "b") if m.startswith(("meta", "giant")) and m.endswith("v") else ("full",)

@lru_cache(None)
def place_table(m):
    """(lat/lon, MP16 photo counts, text features) of the names model m is matched against."""
    z = np.load(D / "places.npz"); ll, n, t = z["ll"], z["n"], text(base_of(m))[0]
    if "fine" in m:
        y = np.load(D / "places2.npz"); x = np.concatenate([np.load(f) for f in sorted((D / f"text2_{base_of(m)}").glob("[0-9]*[0-9].npy"))]); assert len(x) == len(y["n"])
        ll, n, t = np.concatenate([ll, y["ll"]]), np.concatenate([n, np.where(y["region"], np.minimum(y["n"], 1000), y["n"])]), np.concatenate([t, x])
    if "native" in m:  # the average of the English and the local-language prompt where there is one (loop_native.py)
        k = np.load(D / "native.npz")["idx"]; x = np.concatenate([np.load(f) for f in sorted((D / f"text5_{base_of(m)}").glob("[0-9]*[0-9].npy"))]); t = t.copy(); y = t[k] + x; t[k] = y / np.linalg.norm(y, axis=1, keepdims=True)
    if "scene" in m:  # regions in several scenes (loop_scenes.py): text features (regions, scenes, d)
        y = np.load(D / "regions.npz"); x = np.concatenate([np.load(f) for f in sorted((D / f"text4_{base_of(m)}").glob("[0-9]*[0-9].npy"))]); return y["ll"].astype(np.float32), y["n"], x.reshape(len(y["n"]), -1, x.shape[1])
    if "sight" in m or "joint" in m:  # Wikidata sights (loop_sights.py), alone or together with the cities; a sight counts like a city of 100 photos per link^0.5
        y = np.load(D / "sights.npz"); x = np.concatenate([np.load(f) for f in sorted((D / f"text3_{base_of(m)}").glob("[0-9]*[0-9].npy"))]); assert len(x) == len(y["n"]); k = 100 * np.sqrt(y["n"])
        ll, n, t = (y["ll"], k, x) if "sight" in m else (np.concatenate([ll, y["ll"]]), np.concatenate([n, k]), np.concatenate([t, x]))
    return ll.astype(np.float32), n, t

def view_logits(name, m, t): return TEXT_SCALE[base_of(m)] * np.mean([feats(name, base_of(m), v) for v in views_of(m)], 0) @ t.T

@lru_cache(None)
def country_lp(name, m): return lsm(view_logits(name, m, text(base_of(m))[1]))

@lru_cache(None)
def place_lp(name, m, prior=0.3):
    _, n, t = place_table(m)
    if t.ndim == 3: x = view_logits(name, m, t.reshape(-1, t.shape[2])).reshape(-1, *t.shape[:2]); a = x.max(2, keepdims=True); return lsm((a + np.log(np.exp(x - a).mean(2, keepdims=True)))[..., 0] + prior * np.log(n))
    return lsm(view_logits(name, m, t) + prior * np.log(n))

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
    ll = np.load(D / "cells.npz")["rep"][:, 0] if kind == "cell" else place_table(kind)[0]
    return np.array([codes.get(h["cc"], len(codes)) for h in rg.search([tuple(map(float, x)) for x in ll], mode=1, verbose=False)])

def make(name, f, pts="pts"):
    p = np.load(D / f"{pts}_{name}.npz"); v = torch.tensor(I.dist_matrix(p["ll"])); nc = len(np.load(D / "base_dev.npz")["codes"]); k = f.split("_")
    if f == "cell_cc": return by_country(mass(cell_lp(name), source_cc("cell"), nc + 1)[:, :nc], p["cc"])
    if k[0] == "cell": return smooth(v, torch.tensor(np.load(D / "cells.npz")["cen"]), cell_lp(name), float(k[1]))
    if k[0] == "zc": return by_country(country_lp(name, k[1]), p["cc"])
    if k[0] == "zpcc": return by_country(mass(place_lp(name, k[1]), source_cc(k[1]), nc + 1)[:, :nc], p["cc"])
    if k[0] == "zp": return smooth(v, torch.tensor(I.dist_matrix(place_table(k[1])[0])), place_lp(name, k[1]), float(k[2]))
    raise KeyError(f)
