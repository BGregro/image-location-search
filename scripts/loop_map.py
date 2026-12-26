"""Pooled probability map with an expected-score decision (improvement loop).

Every photo gets a few hundred candidate points from GeoCLIP, its MP16 neighbours and the street
neighbours. A small model turns the sources into one probability per point, and the guess is the
point with the highest expected GeoGuessr score under that map.

    python scripts/loop_map.py points      # data/loop/pts_<set>.npz (once)
"""
from __future__ import annotations
import sys
import numpy as np
import loop_score as S
from geolocate.rerank import DEFAULT_WEIGHTS, rerank

N_RAW, N_RER, N_MP, N_ST = 70, 50, 200, 40

def build_points(name):
    import reverse_geocoder as rg
    z = np.load(S.ROOT / f"data/loop/base_{name}.npz")
    n = len(z["ids"]); codes = {c: i for i, c in enumerate(z["codes"])}
    P = N_RAW + N_RER + N_MP + N_ST
    ll = np.zeros((n, P, 2), np.float32); raw = np.full((n, P), -np.inf, np.float32); mass = np.zeros((n, P), np.float32)
    src = np.r_[np.zeros(N_RAW + N_RER), np.ones(N_MP), np.full(N_ST, 2)].astype(np.int8)
    top_idx, top_p, cp, cc_idx, gal = z["top_idx"], z["top_p"], z["country_p"], z["cc_idx"], z["gallery"]
    mp_ll, mp_s, st_ll, st_s = z["mp_ll"], z["mp_sims"], z["nn_latlon"], z["nn_sims"]
    for i in range(n):
        ri, _ = rerank(top_idx[i], top_p[i], cp[i], cc_idx, DEFAULT_WEIGHTS["streetclip"])
        first = top_idx[i][:N_RAW]
        extra = [x for x in ri[:N_RAW + N_RER] if x not in set(first)][:N_RER]
        g = np.r_[first, extra].astype(int); k = len(g)
        m = np.bincount(cc_idx[top_idx[i]], weights=top_p[i], minlength=cp.shape[1])
        lp = dict(zip(top_idx[i], top_p[i]))
        ll[i, :k] = gal[g]; raw[i, :k] = np.log([lp[x] + 1e-12 for x in g]); mass[i, :k] = np.log(m[cc_idx[g]] + 1e-12)
        a = N_RAW + N_RER
        ll[i, a:a + N_MP] = mp_ll[i, :N_MP]; raw[i, a:a + N_MP] = mp_s[i, :N_MP]
        ll[i, a + N_MP:] = st_ll[i, :N_ST]; raw[i, a + N_MP:] = st_s[i, :N_ST]
    cc = [h["cc"] for h in rg.search([tuple(map(float, x)) for x in ll.reshape(-1, 2)], mode=1, verbose=False)]
    cc = np.array([codes.get(c, -1) for c in cc], np.int32).reshape(n, P)
    np.savez(S.ROOT / f"data/loop/pts_{name}.npz", ll=ll, raw=raw, mass=mass, src=src, cc=cc)

def dist_matrix(ll):
    r = np.radians(ll.astype(np.float64)); c = np.cos(r[..., 0])
    v = np.stack([c * np.cos(r[..., 1]), c * np.sin(r[..., 1]), np.sin(r[..., 0])], -1).astype(np.float32)
    return v

if __name__ == "__main__":
    for s in ("dev", "osv", "im2gps"): build_points(s); print(s, flush=True)
