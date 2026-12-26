"""Features of open_clip models (Meta's Perception Encoder) for the loop, resumable. open_clip and timm live outside the project's venv:

    PYTHONPATH=C:/Users/bodag/.cache/loop_pkgs python scripts/loop_oc.py text pel
    PYTHONPATH=C:/Users/bodag/.cache/loop_pkgs python scripts/loop_oc.py images pel dev [LIMIT]
The whole photo is squeezed into the square, as in Meta's own code, so nothing is cropped away. Same files as loop_text.py and loop_feats.py.
"""
import sys, time
import numpy as np
import torch, torch.nn.functional as F
import loop_score as S
from loop_text import CITY
D = S.ROOT / "data/loop"
OC = {"pel": ("PE-Core-L-14-336", "timm/PE-Core-L-14-336"), "peg": ("PE-Core-bigG-14-448", "timm/PE-Core-bigG-14-448"), "dfn": ("ViT-H-14-378-quickgelu", None)}  # dfn: Apple DFN5B, tag of open_clip, research licence
W = {"pel": 1024, "peg": 1280, "dfn": 1024}  # feature widths

def model(m):
    import open_clip
    from huggingface_hub import hf_hub_download
    a, r = OC[m]; torch.set_num_threads(8)
    net, _, pp = open_clip.create_model_and_transforms(a, pretrained=hf_hub_download(r, "open_clip_model.safetensors") if r else "dfn5b", image_resize_mode="squash")
    return net.eval(), pp, open_clip.get_tokenizer(a)

def save(p, x): np.save(p.with_suffix(".tmp.npy"), x); p.with_suffix(".tmp.npy").replace(p)

def text(m, bs=64):
    from geolocate.country import country_label
    net, _, tok = model(m); P, codes = np.load(D / "places.npz"), np.load(D / "base_dev.npz")["codes"]
    T = [t.format(x) for x in P["names"] for t in CITY] + [t.format(country_label(c)) for c in codes for t in CITY + ["{}.", "a landscape in {}.", "a street in {}."]]
    out = D / f"text_{m}"; out.mkdir(exist_ok=True); t0 = time.time()
    for lo in range(0, len(T), 1024):
        p = out / f"{lo:06d}.npy"
        if p.exists(): continue
        with torch.inference_mode(): save(p, np.concatenate([F.normalize(net.encode_text(tok(T[b:b+bs])), dim=-1).numpy() for b in range(lo, min(lo + 1024, len(T)), bs)]))
        print(m, "text", lo, len(T), round(time.time() - t0), flush=True)

def images(m, s, limit=None, bs=16):
    from PIL import Image
    net, pp, _ = model(m); z = np.load(D / f"base_{s}.npz"); ids = list(z["ids"]); out = D / f"feats_{s}/{m}_full"; out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    need = set(np.flatnonzero(z["street_p"] < float(z["threshold"])) // bs * bs) if s == "osv" else None
    for lo in range(0, min(len(ids), limit or len(ids)), bs):
        p = out / f"{lo:05d}.npy"
        if p.exists(): continue
        if need is not None and lo not in need: save(p, np.zeros((len(ids[lo:lo+bs]), W[m]), np.float32)); continue
        x = torch.stack([pp(Image.open(S.ROOT / "data" / S.SETS[s] / "images" / f"{i}.jpg").convert("RGB")) for i in ids[lo:lo+bs]])
        with torch.inference_mode(): save(p, F.normalize(net.encode_image(x), dim=-1).numpy())
        if lo // bs % 8 == 0: print(m, s, lo, len(ids), round(time.time() - t0), flush=True)

def centre(m, s, order, bs=16):
    """Second view: the undistorted centre square. `order` = photo numbers, most wanted first; one file per photo, resumable."""
    from PIL import Image
    ids = np.load(D / f"base_{s}.npz")["ids"]; out = D / f"feats_{s}/{m}_centre"; out.mkdir(parents=True, exist_ok=True); todo = [int(i) for i in order if not (out / f"p{i}.npy").exists()]; t0 = time.time()
    if not todo: return
    net, pp, _ = model(m)
    for lo in range(0, len(todo), bs):
        x = []
        for i in todo[lo:lo+bs]:
            im = Image.open(S.ROOT / "data" / S.SETS[s] / "images" / f"{ids[i]}.jpg").convert("RGB"); w, h = im.size; q = min(w, h); x.append(pp(im.crop(((w - q) // 2, (h - q) // 2, (w - q) // 2 + q, (h - q) // 2 + q))))
        with torch.inference_mode(): y = F.normalize(net.encode_image(torch.stack(x)), dim=-1).numpy()
        for i, v in zip(todo[lo:lo+bs], y): np.save(out / f"p{i}.npy", v)
        print(m, s, "centre", lo, len(todo), round(time.time() - t0), flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "centre": centre(sys.argv[2], sys.argv[3], np.load(sys.argv[4])); sys.exit()
    text(sys.argv[2]) if sys.argv[1] == "text" else images(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else None)
