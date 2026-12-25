"""Text features of place names (countries and the cities MP16 covers) for zero-shot matching. Resumable.

    python scripts/loop_text.py places                 # data/loop/places.npz
    python scripts/loop_text.py embed gopt|so400m|streetclip
"""
import csv, collections, sys, time
import numpy as np
import torch, torch.nn.functional as F
import loop_score as S
from geolocate.mp16 import g3_dir, METADATA
D = S.ROOT / "data/loop"
CITY = ["a photo of {}.", "a photo taken in {}."]
def places(minimum=60):
    from geolocate.mp16 import latlon_table
    ll = latlon_table(); g = collections.defaultdict(list)
    with open(g3_dir() / METADATA, newline="", encoding="utf-8") as h:
        for i, x in enumerate(csv.DictReader(h)):
            c = (x["city"] or x["county"], x["state"] or x["region"], x["country"], x["country_code"])
            if c[0] and c[2]: g[c].append(i)
    keep = {k: v for k, v in g.items() if len(v) >= minimum}; per = collections.Counter(k[3] for k in keep)
    keep |= {k: v for k, v in g.items() if per[k[3]] < 5 and len(v) >= 8}
    K = sorted(keep, key=lambda k: -len(keep[k])); names = [", ".join(p for p in k[:3] if p) for k in K]
    pos = np.array([np.median(ll[keep[k]], 0) for k in K]); np.savez(D / "places.npz", names=np.array(names), ll=pos, n=np.array([len(keep[k]) for k in K]), cc=np.array([k[3].upper() for k in K]))
    print(len(K), names[:3], names[-3:])
def embed(m, bs=32):
    torch.set_num_threads(3); from transformers import AutoTokenizer, CLIPModel, AutoProcessor, SiglipModel
    from geolocate.country import country_label
    P = np.load(D / "places.npz"); codes = np.load(D / "base_dev.npz")["codes"]
    texts = [t.format(x) for x in P["names"] for t in CITY] + [t.format(country_label(c)) for c in codes for t in CITY + ["{}.", "a landscape in {}.", "a street in {}."]]
    if m in ("meta", "giant"):
        from transformers import MetaClip2TextModelWithProjection; r = f"facebook/metaclip-2-worldwide-{dict(meta='huge', giant='giant')[m]}-378"; net = MetaClip2TextModelWithProjection.from_pretrained(r, dtype=torch.float32).eval(); tok = AutoTokenizer.from_pretrained(r); kw = dict(padding=True, truncation=True, max_length=77)
    elif m == "streetclip": net = CLIPModel.from_pretrained("geolocal/StreetCLIP").eval(); tok = AutoTokenizer.from_pretrained("geolocal/StreetCLIP"); kw = dict(padding=True, truncation=True, max_length=77)
    else:
        r = {"gopt": "google/siglip2-giant-opt-patch16-256", "so400m": "google/siglip2-so400m-patch16-256"}[m]; net = SiglipModel.from_pretrained(r).eval(); tok = AutoProcessor.from_pretrained(r).tokenizer
        kw = dict(padding="max_length", truncation=True, max_length=64); texts = [t.lower() for t in texts]
    out = D / f"text_{m}"; out.mkdir(exist_ok=True); t0 = time.time()
    for lo in range(0, len(texts), 1024):
        p = out / f"{lo:06d}.npy"
        if p.exists(): continue
        o = []
        with torch.inference_mode():
            for b in range(lo, min(lo + 1024, len(texts)), bs):
                f = net(input_ids=tok(texts[b:b+bs], return_tensors="pt", **kw)["input_ids"]).text_embeds if m in ("meta", "giant") else net.get_text_features(input_ids=tok(texts[b:b+bs], return_tensors="pt", **kw)["input_ids"]) if m != "streetclip" else net.get_text_features(**tok(texts[b:b+bs], return_tensors="pt", **kw))
                f = f if isinstance(f, torch.Tensor) else f.pooler_output; o.append(F.normalize(f, dim=-1).numpy())
        np.save(p.with_suffix(".tmp.npy"), np.concatenate(o)); p.with_suffix(".tmp.npy").replace(p); print(m, lo, len(texts), round(time.time() - t0), flush=True)
    if m in ("meta", "giant"): return  # its learned scale is 100
    if m != "streetclip": np.save(D / f"scale_{m}.npy", np.array([net.logit_scale.exp().item(), net.logit_bias.item() if hasattr(net, "logit_bias") else 0.0]))
    else: np.save(D / f"scale_{m}.npy", np.array([net.logit_scale.exp().item(), 0]))
if __name__ == "__main__": places() if sys.argv[1] == "places" else embed(sys.argv[2])
