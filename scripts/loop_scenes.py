"""States and regions of the world matched in several everyday scenes (round 15): countryside, village, mountains, coast, people ...

    python scripts/loop_scenes.py places            # data/loop/regions.npz
    [PYTHONPATH as in loop_oc.py] python scripts/loop_scenes.py embed peg|giant    # data/loop/text4_<m>/, resumable
A region's score is the average probability over its scenes (loop_fields.py, models "<m>scene").
"""
import collections, csv, sys, time
import numpy as np
import loop_score as S
D = S.ROOT / "data/loop"
SCENES = ["a photo of the countryside in {}.", "a village or small town in {}.", "mountains, hills or forest in {}.", "the coast, a river or a lake in {}.", "a street with houses in {}.", "local people and daily life in {}."]

def places(minimum=60):
    from geolocate.mp16 import METADATA, g3_dir, latlon_table
    ll = latlon_table(); g = collections.defaultdict(list)
    with open(g3_dir() / METADATA, newline="", encoding="utf-8") as h:
        for i, x in enumerate(csv.DictReader(h)):
            r = x["state"] or x["region"]
            if x["country"]: g[f"{r}, {x['country']}" if r else x["country"]].append(i)
    K = sorted((k for k, v in g.items() if len(v) >= minimum), key=lambda k: -len(g[k]))
    np.savez(D / "regions.npz", names=np.array(K), ll=np.array([np.median(ll[g[k]], 0) for k in K]), n=np.array([len(g[k]) for k in K])); print(len(K), K[::len(K) // 12])

def embed(m, bs=32):
    import torch, torch.nn.functional as F
    if m == "peg": import loop_oc; net, _, tok = loop_oc.model(m); enc = lambda b: net.encode_text(tok(b))
    else:
        from transformers import AutoTokenizer, MetaClip2TextModelWithProjection
        from loop_feats import META
        torch.set_num_threads(8); net = MetaClip2TextModelWithProjection.from_pretrained(META[m], dtype=torch.float32).eval(); tok = AutoTokenizer.from_pretrained(META[m]); enc = lambda b: net(input_ids=tok(b, return_tensors="pt", padding=True, truncation=True, max_length=77)["input_ids"]).text_embeds
    T = [s.format(x) for x in np.load(D / "regions.npz")["names"] for s in SCENES]; out = D / f"text4_{m}"; out.mkdir(exist_ok=True); t0 = time.time()
    for lo in range(0, len(T), 1024):
        p = out / f"{lo:06d}.npy"
        if p.exists(): continue
        with torch.inference_mode(): o = [F.normalize(enc(T[b:min(b+bs, lo+1024)]), dim=-1).numpy() for b in range(lo, min(lo + 1024, len(T)), bs)]
        np.save(p.with_suffix(".tmp.npy"), np.concatenate(o)); p.with_suffix(".tmp.npy").replace(p); print(m, lo, len(T), round(time.time() - t0), flush=True)

if __name__ == "__main__": sys.stdout.reconfigure(encoding="utf-8"); places() if sys.argv[1] == "places" else embed(sys.argv[2])
