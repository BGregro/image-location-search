"""Image features of larger models for the loop, one file per batch (resumable).

    python scripts/loop_feats.py --view full [--sets dev im2gps osv]
Views: full (each model's own preprocessing), flip, a and b (the two end squares of the photo).
"""
from __future__ import annotations
import argparse, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
import loop_score as S

META = {"meta": "facebook/metaclip-2-worldwide-huge-378", "giant": "facebook/metaclip-2-worldwide-giant-378"}

def view(im, v):
    im = im.convert("RGB")
    if v == "full": return im
    if v == "flip": return ImageOps.mirror(im)
    w, h = im.size; m = min(w, h)
    if v == "a": return im.crop((0, 0, m, m))
    return im.crop((w - m, h - m, w, h))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--view", default="full"); ap.add_argument("--sets", nargs="+", default=["dev", "im2gps", "osv"])
    ap.add_argument("--models", nargs="+", default=["gopt", "so400m", "streetclip"]); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    from transformers import AutoImageProcessor, CLIPModel, CLIPProcessor, SiglipVisionModel
    M = {}
    for m in a.models:
        if m in ("streetclip", "clipl"):  # clipl = the encoder of the MP16 vectors
            r = {"streetclip": "geolocal/StreetCLIP", "clipl": "openai/clip-vit-large-patch14"}[m]; c = CLIPModel.from_pretrained(r).eval(); pr = CLIPProcessor.from_pretrained(r)
            def f(ims, c=c, pr=pr):
                o = c.get_image_features(pixel_values=pr(images=ims, return_tensors="pt")["pixel_values"])
                return o if isinstance(o, torch.Tensor) else o.pooler_output
        elif m in META:  # vision half only, to save memory
            from transformers import MetaClip2VisionModelWithProjection; c = MetaClip2VisionModelWithProjection.from_pretrained(META[m], dtype=torch.float32).eval(); pr = AutoImageProcessor.from_pretrained(META[m])
            def f(ims, c=c, pr=pr): return c(pixel_values=pr(images=ims, return_tensors="pt")["pixel_values"]).image_embeds
        else:
            repo = {"gopt": "google/siglip2-giant-opt-patch16-256", "so400m": "google/siglip2-so400m-patch16-256"}[m]
            c = SiglipVisionModel.from_pretrained(repo).eval(); pr = AutoImageProcessor.from_pretrained(repo)
            def f(ims, c=c, pr=pr): return c(pixel_values=pr(images=ims, return_tensors="pt")["pixel_values"]).pooler_output
        M[m] = f
    for s in a.sets:
        ids = list(np.load(S.ROOT / f"data/loop/base_{s}.npz")["ids"])
        for m, f in M.items():
            out = S.ROOT / f"data/loop/feats_{s}/{m}_{a.view}"; out.mkdir(parents=True, exist_ok=True); t0, n = time.time(), 0
            if s == "osv":  # only batches with a photo the router calls everyday matter; the rest stay zero
                z = np.load(S.ROOT / "data/loop/base_osv.npz"); need = set(np.flatnonzero(z["street_p"] < float(z["threshold"])) // a.batch * a.batch)
                w = {"clipl": 768, "streetclip": 768, "so400m": 1152, "gopt": 1536, "meta": 1024, "giant": 1280}[m]
                for lo in range(0, len(ids), a.batch):
                    if lo not in need and not (out / f"{lo:05d}.npy").exists(): np.save(out / f"{lo:05d}.npy", np.zeros((len(ids[lo:lo + a.batch]), w), np.float32))
            for lo in range(0, len(ids), a.batch):
                p = out / f"{lo:05d}.npy"
                if p.exists(): continue
                ims = [view(Image.open(S.ROOT / "data" / S.SETS[s] / "images" / f"{i}.jpg"), a.view) for i in ids[lo:lo + a.batch]]
                with torch.inference_mode(): x = F.normalize(f(ims), dim=-1).float().numpy()
                np.save(p.with_suffix(".tmp.npy"), x); p.with_suffix(".tmp.npy").replace(p); n += len(ims)
            print(f"{s} {m} {a.view}: {n} photos, {(time.time()-t0)/max(n,1):.2f} s each", flush=True)

if __name__ == "__main__": main()
