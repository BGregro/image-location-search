"""Finer place list for MetaCLIP 2: smaller towns (10+ MP16 photos) and states or regions, besides places.npz.

    python scripts/loop_places2.py places     # data/loop/places2.npz (only the new names)
    python scripts/loop_places2.py embed      # data/loop/text2_meta/, resumable
"""
import collections, csv, sys, time
import numpy as np
import torch, torch.nn.functional as F
import loop_score as S
from geolocate.mp16 import METADATA, g3_dir, latlon_table
D = S.ROOT / "data/loop"

def places(minimum=10):
    ll = latlon_table(); old = set(np.load(D / "places.npz")["names"]); g, st = collections.defaultdict(list), collections.defaultdict(list)
    with open(g3_dir() / METADATA, newline="", encoding="utf-8") as h:
        for i, x in enumerate(csv.DictReader(h)):
            r = x["state"] or x["region"]
            if not x["country"]: continue
            c = x["city"] or x["county"]
            if c: g[", ".join(p for p in (c, r, x["country"]) if p)].append(i)
            if r: st[f"{r}, {x['country']}"].append(i)
    new = {k: v for k, v in g.items() if k not in old and len(v) >= minimum}; reg = {k: v for k, v in st.items() if k not in old and k not in new and len(v) >= 30}
    n = {**new, **reg}; K = sorted(n, key=lambda k: -len(n[k]))
    np.savez(D / "places2.npz", names=np.array(K), ll=np.array([np.median(ll[n[k]], 0) for k in K]), n=np.array([len(n[k]) for k in K]), region=np.array([k in reg for k in K])); print(len(new), "towns", len(reg), "regions", K[:3], K[-3:])

def embed(bs=32, threads=2):
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(threads); r = "facebook/metaclip-2-worldwide-huge-378"; net = AutoModel.from_pretrained(r, dtype=torch.float32).eval(); tok = AutoTokenizer.from_pretrained(r)
    T = [f"a photo taken in {x}." for x in np.load(D / "places2.npz")["names"]]; out = D / "text2_meta"; out.mkdir(exist_ok=True); t0 = time.time()
    for lo in range(0, len(T), 1024):
        p = out / f"{lo:06d}.npy"
        if p.exists(): continue
        o = []
        with torch.inference_mode():
            for b in range(lo, min(lo + 1024, len(T)), bs):
                f = net.get_text_features(input_ids=tok(T[b:b+bs], return_tensors="pt", padding=True, truncation=True, max_length=77)["input_ids"]); o.append(F.normalize(f if isinstance(f, torch.Tensor) else f.pooler_output, dim=-1).numpy())
        np.save(p.with_suffix(".tmp.npy"), np.concatenate(o)); p.with_suffix(".tmp.npy").replace(p); print(lo, len(T), round(time.time() - t0), flush=True)
{"places": places, "embed": embed}[sys.argv[1]]()
