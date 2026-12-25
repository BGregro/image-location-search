"""Region classifier on the CLIP vectors of MP16 (outdoor photos), trained on this CPU.

    python scripts/loop_cells.py cells              # data/loop/cells.npz
    python scripts/loop_cells.py train --epochs 6   # data/loop/cellnet.pt, resumable
    python scripts/loop_cells.py predict            # data/loop/cellp_<set>.npz

Cells: the map is halved at the median photo until a cell holds at most 1,500 photos. Labels are
smoothed over nearby cells (as PIGEON does). 1% of the photographers are held out to watch training.
"""
from __future__ import annotations
import argparse, time
import numpy as np
import torch
import loop_score as S
from geolocate.mp16 import latlon_table

D = S.ROOT / "data/loop"
unit = lambda ll: (lambda r: np.stack([np.cos(r[:, 0]) * np.cos(r[:, 1]), np.cos(r[:, 0]) * np.sin(r[:, 1]), np.sin(r[:, 0])], 1).astype(np.float32))(np.radians(ll.astype(np.float64)))

def make_cells(limit=1500, reps=4):
    from sklearn.cluster import KMeans
    ll = latlon_table(); m = np.load(D / "mp16_meta.npz"); rows = np.flatnonzero((m["indoor"] < 0.6) & np.isfinite(ll).all(1))
    cell = np.full(len(ll), -1, np.int32); leaves = []; stack = [rows]
    while stack:
        r = stack.pop(); x = ll[r]; ext = np.ptp(x, 0) * [1, np.cos(np.radians(x[:, 0].mean()))]; a = int(ext[1] > ext[0]); cut = np.median(x[:, a]); left = x[:, a] < cut
        if len(r) <= limit or ext.max() < 0.02 or not left.any(): leaves.append(r); continue
        stack += [r[left], r[~left]]
    rep, share, cen = np.zeros((len(leaves), reps, 2), np.float32), np.zeros((len(leaves), reps), np.float32), np.zeros((len(leaves), 3), np.float32)
    for c, r in enumerate(leaves):
        cell[r] = c; u = unit(ll[r]); cen[c] = u.mean(0) / np.linalg.norm(u.mean(0)); k = min(reps, len(np.unique(ll[r], axis=0)))
        km = KMeans(k, n_init=1, random_state=0).fit(u)
        for j in range(k):
            q = np.flatnonzero(km.labels_ == j); rep[c, j] = ll[r[q[np.argmin(((u[q] - np.median(u[q], 0)) ** 2).sum(1))]]]; share[c, j] = len(q) / len(r)
    np.savez(D / "cells.npz", cell=cell, rep=rep, share=share, cen=cen); print(len(rows), "photos,", len(leaves), "cells")

class Net(torch.nn.Module):
    def __init__(self, out, h=1536, inp=768, drop=0.15):
        super().__init__(); L, N = torch.nn.Linear, torch.nn.LayerNorm
        self.i = L(inp, h); self.b = torch.nn.ModuleList([torch.nn.Sequential(N(h), L(h, h), torch.nn.GELU(), torch.nn.Dropout(drop), L(h, h)) for _ in range(2)]); self.n = N(h); self.o = L(h, out)
    def forward(self, x):
        x = self.i(x * 27.0)
        for b in self.b: x = x + b(x)
        return self.o(self.n(x))

def train(epochs, bs=1024, lr=1e-3, smooth=75.0, name="cellnet", threads=6):
    torch.set_num_threads(threads); torch.manual_seed(0)
    C = np.load(D / "cells.npz"); cell, cen = C["cell"], torch.tensor(C["cen"]); E = np.load(D / "e768.npy", mmap_mode="r"); u = unit(latlon_table())
    au = np.load(D / "mp16_meta.npz")["author"]; held = np.random.default_rng(0).random(au.max() + 1) < 0.01
    rows = np.flatnonzero((cell >= 0) & ~held[au]); val = np.random.default_rng(1).permutation(np.flatnonzero((cell >= 0) & held[au]))[:8000]
    net = Net(len(cen)); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.03); total = epochs * (len(rows) // bs); step = 0; ck = D / f"{name}.ck"
    if ck.exists(): s = torch.load(ck, weights_only=True); net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); step = s["step"]
    E = np.array(E)  # 6.3 GB in RAM: random access
    def check():
        net.eval(); a = []
        with torch.inference_mode():
            for b in np.array_split(val, 8):
                top = net(torch.tensor(E[b].astype(np.float32))).argmax(1).numpy(); a.append(2 * 6371 * np.arcsin(np.clip(np.linalg.norm(C["cen"][top] - u[b], axis=1) / 2, 0, 1)))
        net.train(); k = np.concatenate(a); return f"held-out photographers: <=25 km {(k<=25).mean():.1%} <=200 {(k<=200).mean():.1%} <=750 {(k<=750).mean():.1%} points {(5000*np.exp(-k/1492.7)).mean():.0f}"
    t0, s0, run = time.time(), step, 0.0; order, oe = None, -1
    while step < total:
        e, i = divmod(step, len(rows) // bs)
        if e != oe: order, oe = np.random.default_rng(100 + e).permutation(rows), e
        b = np.sort(order[i * bs:(i + 1) * bs]); x = torch.tensor(E[b].astype(np.float32)); y = torch.tensor(u[b])
        d = 2 * 6371 * torch.asin((torch.cdist(y, cen, compute_mode="use_mm_for_euclid_dist") / 2).clamp(max=1)); own = torch.tensor(cell[b]).long()
        tgt = torch.exp(-(d - d.min(1, keepdim=True).values) / smooth); tgt = 0.5 * tgt / tgt.sum(1, keepdim=True); tgt[torch.arange(len(b)), own] += 0.5
        for g in opt.param_groups: g["lr"] = lr * min(1, step / 500) * (0.5 * (1 + np.cos(np.pi * step / total)) + 0.01)
        loss = -(tgt * torch.log_softmax(net(x), 1)).sum(1).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1; run = 0.99 * run + 0.01 * loss.item()
        if step % 500 == 0: print(f"{step}/{total} loss {loss.item():.3f} {(time.time()-t0)/(step-s0):.2f} s/step", check() if step % 1000 == 0 else "", flush=True)
        if step % 1000 == 0 or step == total: torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step}, ck.with_suffix(".tmp")); ck.with_suffix(".tmp").replace(ck)
    torch.save(net.state_dict(), D / f"{name}.pt"); print("final", check())

def predict(name="cellnet", out="cellp", sets=("dev", "osv", "im2gps")):
    C = np.load(D / "cells.npz"); net = Net(len(C["cen"])); net.load_state_dict(torch.load(D / f"{name}.pt", weights_only=True)); net.eval()
    for s in sets:
        q = np.load(D / f"base_{s}.npz")["q"][:, :768]
        with torch.inference_mode(): lp = torch.log_softmax(net(torch.tensor(q)), 1).numpy()
        np.savez(D / f"{out}_{s}.npz", lp=lp.astype(np.float32))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("do"); ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--threads", type=int, default=5); a = ap.parse_args()
    {"cells": make_cells, "train": lambda: train(a.epochs, threads=a.threads), "predict": predict}[a.do]()
