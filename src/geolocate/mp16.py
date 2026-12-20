"""Look a photo up among 4.1M geotagged Flickr photos (MP16-Pro), with G3's index.

G3 (Jia et al., NeurIPS 2024, Apache-2.0) published a FAISS index over the
MP16-Pro photos (Jia-py/G3-checkpoint: g3.index, 38 GB) and the image encoder
that made it (g3.pth). Our street lookup (retrieval.py) only searches
Mapillary street photos; MP16 is everyday Flickr photos, like Im2GPS.

Query vector, exactly as G3's IndexSearch.py builds it (2304-d):
    e  = CLIP ViT-L/14 visual_projection(pooled vision output)      (768)
    concat( e / |e|,  f1(e) / |f1(e)|,  f2(e) / |f2(e)| )
where f1, f2 are G3's two learned 2-layer MLPs (vision_projection_else_1/2).
All weights come from g3.pth (CLIP's are frozen copies); only CLIP's small
config files are fetched from openai/clip-vit-large-patch14.

The index is an IndexFlatIP: a header, then 4,122,119 x 2304 float32. It is
not loaded with faiss (38 GB of RAM): the float block is memory-mapped and
scanned once in chunks for all queries together, keeping a running top-k.
The scan saves its state every few chunks and resumes after a crash.

Row i of the index is row i of metadata/MP16_Pro_filtered.csv in the gated
Jia-py/MP16-Pro dataset, which gives the coordinates.
"""

from __future__ import annotations

import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geo import haversine_km

CLIP_REPO = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
DIM = 2304
HEADER_MAGIC = b"IxFI"


def g3_dir() -> Path:
    base = os.environ.get("GEOLOCATE_CACHE") or Path.home() / ".cache" / "geolocate"
    return Path(base) / "g3"


# --- the index file ---------------------------------------------------------
def read_header(path: Path) -> tuple[int, int, int]:
    """(d, ntotal, byte offset of the float32 block) of a FAISS IndexFlat file, checked."""
    with open(path, "rb") as f:
        head = f.read(45)
    magic, d, ntotal, _, _, trained, metric, count = struct.unpack("<4siqqq?iq", head)
    if magic != HEADER_MAGIC:
        raise ValueError(f"not an IndexFlatIP file: magic {magic!r}")
    if metric != 0:
        raise ValueError(f"expected inner-product metric (0), got {metric}")
    if count != d * ntotal:
        raise ValueError(f"float count {count} != d * ntotal = {d * ntotal}")
    return d, ntotal, len(head)


def open_index(path: Path, rows: int | None = None) -> np.memmap:
    """(ntotal, d) float32 memory map of the index vectors. `rows` limits it to a
    prefix (for a file that is still downloading)."""
    d, ntotal, offset = read_header(path)
    have = (os.path.getsize(path) - offset) // (4 * d)
    n = min(ntotal, have if rows is None else min(rows, have))
    return np.memmap(path, dtype=np.float32, mode="r", offset=offset, shape=(n, d))


def search(index: np.ndarray, queries: np.ndarray, k: int = 50, chunk: int = 32768, state: Path | None = None,
           save_every: int = 8, progress=None) -> tuple[np.ndarray, np.ndarray]:
    """Exact inner-product top-k of every query over all index rows, in one pass.

    Returns (ids (q, k) int64, sims (q, k) float32), best first. With `state`,
    the running top-k is saved every `save_every` chunks and a re-run resumes
    from there (the queries must be the same)."""
    q = np.ascontiguousarray(queries, dtype=np.float32)
    nq = len(q)
    best_s = np.full((nq, k), -np.inf, dtype=np.float32)
    best_i = np.full((nq, k), -1, dtype=np.int64)
    start = 0
    fingerprint = np.float64(q.sum()), nq, len(index), k
    if state is not None and state.exists():
        with np.load(state) as s:  # closed again at once: Windows can't replace an open file
            if tuple(s["fingerprint"]) == tuple(np.float64(x) for x in fingerprint):
                best_s, best_i, start = s["best_s"].copy(), s["best_i"].copy(), int(s["next_row"])
    t0, done = time.time(), 0
    for n, lo in enumerate(range(start, len(index), chunk)):
        block = np.asarray(index[lo : lo + chunk])  # reads this chunk from disk
        sims = q @ block.T  # (nq, chunk)
        kk = min(k, sims.shape[1])
        part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
        cand_s = np.concatenate([best_s, np.take_along_axis(sims, part, axis=1)], axis=1)
        cand_i = np.concatenate([best_i, part + lo], axis=1)
        top = np.argpartition(-cand_s, k - 1, axis=1)[:, :k]
        best_s, best_i = np.take_along_axis(cand_s, top, axis=1), np.take_along_axis(cand_i, top, axis=1)
        done += len(block)
        if state is not None and (n + 1) % save_every == 0:
            _save_state(state, best_s, best_i, lo + len(block), fingerprint)
        if progress:
            progress(lo + len(block), len(index), time.time() - t0, done)
    if state is not None:
        _save_state(state, best_s, best_i, len(index), fingerprint)
    order = np.argsort(-best_s, axis=1)
    return np.take_along_axis(best_i, order, axis=1), np.take_along_axis(best_s, order, axis=1)


def _save_state(path: Path, best_s, best_i, next_row, fingerprint) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, best_s=best_s, best_i=best_i, next_row=next_row, fingerprint=np.array(fingerprint, dtype=np.float64))
    tmp.replace(path)


# --- the query encoder -----------------------------------------------------
class G3Encoder:
    """G3's image side: CLIP ViT-L/14 + two projections, from g3.pth."""

    def __init__(self, checkpoint: Path | None = None, device: str = "cpu"):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

        cfg = CLIPVisionConfig.from_pretrained(hf_hub_download(CLIP_REPO, "config.json", revision=CLIP_REVISION))
        self.processor = CLIPImageProcessor.from_pretrained(
            str(Path(hf_hub_download(CLIP_REPO, "preprocessor_config.json", revision=CLIP_REVISION)).parent))
        sd = torch.load(checkpoint or g3_dir() / "g3.pth", map_location="cpu", weights_only=True)

        def mlp():
            return torch.nn.Sequential(torch.nn.Linear(768, 768), torch.nn.ReLU(), torch.nn.Linear(768, 768))

        self.vision = CLIPVisionModel(cfg)
        vis = {k[len("vision_model."):]: v for k, v in sd.items() if k.startswith("vision_model.")}
        # Older transformers wrap the tower in .vision_model; newer ones don't.
        (getattr(self.vision, "vision_model", None) or self.vision).load_state_dict(vis, strict=True)
        self.proj = torch.nn.Linear(1024, 768, bias=False)
        self.proj.load_state_dict({"weight": sd["vision_projection.weight"]})
        self.f1, self.f2 = mlp(), mlp()
        for name, m in (("vision_projection_else_1", self.f1), ("vision_projection_else_2", self.f2)):
            m.load_state_dict({k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".")})
        self.modules = torch.nn.ModuleList([self.vision, self.proj, self.f1, self.f2]).to(device).eval()
        self.torch, self.device = torch, device

    def embed(self, images, batch: int = 16) -> np.ndarray:
        """(n, 2304) float32 query vectors (each third L2-normalised, like G3's index)."""
        F = self.torch.nn.functional
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(images), batch):
                ims = [im.convert("RGB") for im in images[i : i + batch]]
                px = self.processor(images=ims, return_tensors="pt")["pixel_values"].to(self.device)
                e = self.proj(self.vision(pixel_values=px).pooler_output)
                parts = [F.normalize(e, dim=-1), F.normalize(self.f1(e), dim=-1), F.normalize(self.f2(e), dim=-1)]
                out.append(self.torch.cat(parts, dim=1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, DIM), dtype=np.float32)


# --- coordinates and the opt-in `mp16` method ---------------------------------------------

METADATA = Path("mp16") / "metadata" / "MP16_Pro_filtered.csv"


def latlon_table() -> np.ndarray | None:
    """(4,122,119, 2) float32 lat/lon of every index row, or None if the MP16-Pro metadata isn't downloaded.

    The 747 MB CSV is read once and kept as a 33 MB .npy next to it."""
    csv = g3_dir() / METADATA
    npy = csv.with_name("latlon.npy")
    if npy.exists() and (not csv.exists() or npy.stat().st_mtime >= csv.stat().st_mtime):
        return np.load(npy)
    if not csv.exists():
        return None
    import csv as csvlib  # standard library: the mp16 method shouldn't need pandas

    with open(csv, newline="", encoding="utf-8") as f:
        rows = csvlib.reader(f)
        head = next(rows)
        la, lo = head.index("LAT"), head.index("LON")
        ll = np.array([(float(r[la]), float(r[lo])) for r in rows], dtype=np.float32).reshape(-1, 2)
    tmp = npy.with_suffix(".tmp.npy")
    np.save(tmp, ll)
    os.replace(tmp, npy)
    return ll


@dataclass(frozen=True)
class MP16Settings:
    """Weights of the MP16 vote added to auto's score (from scripts/eval_mp16.py:
    everyday weight tuned on im2gps3k, street weight on the OSV-5M sample)."""

    weight_street: float = 0.0
    weight_everyday: float = 0.2
    radius_km: float = 25.0
    guesses: int = 5  # auto's and mp16's guesses that become candidates
    neighbours: int = 50
    reranker: bool = True  # everyday photos: learned reranker (mp16_rerank.npz) instead of weight_everyday


def combine_ranked(auto_ll, auto_p, mp_ll, mp_p, w: float, radius_km: float = 25.0):
    """Rank auto's and mp16's candidates by auto(c) + w * mp16(c).

    auto(c): highest auto probability among auto's guesses within radius_km of c;
    mp16(c): summed share of mp16's vote clusters within radius_km. With w = 0
    the order of auto's own guesses is unchanged (ties keep auto first).
    Returns (candidates (n, 2), scores (n,), order best first)."""
    from .same_place import cross_km

    auto_ll, mp_ll = np.asarray(auto_ll, float).reshape(-1, 2), np.asarray(mp_ll, float).reshape(-1, 2)
    cands = np.concatenate([auto_ll, mp_ll])
    a = np.where(cross_km(cands, auto_ll) <= radius_km, np.asarray(auto_p, float)[None, :], 0).max(1, initial=0)
    m = np.where(cross_km(cands, mp_ll) <= radius_km, np.asarray(mp_p, float)[None, :], 0).sum(1)
    scores = a + w * m
    return cands, scores, np.argsort(-scores, kind="stable")


def mp16_vote(latlon: np.ndarray, sims: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Similarity-weighted vote over the neighbours (retrieval.vote): (k, 2) guesses and their shares."""
    from .retrieval import vote

    picks = vote(np.asarray(latlon, float), np.asarray(sims, float), k)
    return np.array([latlon[i] for i, _ in picks], float).reshape(-1, 2), np.array([p for _, p in picks], float)


class MP16Locator:
    """`auto`, plus a lookup among 4.1M geotagged Flickr photos (G3's MP16 index).

    Same interface as GeoCLIPLocator. Everyday photos are reranked by a small
    learned model (mp16_rerank.py, scripts/eval_mp16_rerank.py); street photos
    keep auto's guesses. Needs g3.pth, g3.index (38 GB) and the MP16-Pro metadata (scripts/download_mp16.py). Slow on CPU: every call reads
    the whole index from disk once (~1.5 min), however many photos it gets, so
    pass many photos at once."""

    def __init__(self, settings: MP16Settings = MP16Settings()):
        from .router import AutoLocator

        self.settings = settings
        self.latlon = latlon_table()
        index_path = g3_dir() / "g3.index"
        if self.latlon is None or not index_path.exists():
            raise FileNotFoundError(
                "The mp16 method needs G3's index and the MP16-Pro coordinates: accept the terms at "
                "https://huggingface.co/datasets/Jia-py/MP16-Pro, run `hf auth login`, then `python scripts/download_mp16.py`.")
        self.index = open_index(index_path)
        if len(self.index) != len(self.latlon):
            raise ValueError(f"g3.index has {len(self.index):,} rows but the metadata {len(self.latlon):,}")
        self.encoder = G3Encoder()
        self.auto = AutoLocator()
        self.scorer = None
        if settings.reranker:
            from .mp16_rerank import MODEL_FILE, LinearScorer

            self.scorer = LinearScorer.load(MODEL_FILE) if MODEL_FILE.exists() else None

    def predict(self, images, top_k: int = 5):
        from .model import Guess

        s = self.settings
        base = self.auto.predict(images, max(top_k, s.guesses))
        rows, sims = search(self.index, self.encoder.embed(images), s.neighbours)
        results = []
        for n, guesses in enumerate(base):
            head = guesses[: s.guesses]
            a_p = np.array([g.prob for g in head], float)
            m_ll, m_p = mp16_vote(self.latlon[rows[n]], sims[n], s.guesses)
            street = bool(self.auto.last_is_street[n])
            w = s.weight_street if street else s.weight_everyday
            a_ll, a_pn, m_pn = [[g.lat, g.lon] for g in head], a_p / max(a_p.sum(), 1e-12), m_p / max(m_p.sum(), 1e-12)
            if not street and self.scorer is not None and n in self.auto.last_country_p:
                from .mp16_rerank import candidate_features, country_logp

                pts = np.concatenate([np.asarray(a_ll, float).reshape(-1, 2), m_ll])
                clp, _ = country_logp(pts, self.auto.last_country_p[n], self.auto.everyday.country.codes)
                cands, f = candidate_features(a_ll, a_pn, m_ll, m_pn, self.latlon[rows[n]], sims[n], clp)
                z = self.scorer.score(f)
                scores, order, w = 1 / (1 + np.exp(-z)), np.argsort(-z, kind="stable"), 1.0
            else:
                cands, scores, order = combine_ranked(a_ll, a_pn, m_ll, m_pn, w, s.radius_km)
            out, kept = [], []
            for o in order:
                if any(haversine_km(*cands[o], *c) <= s.radius_km for c in kept):
                    continue  # one guess per 25 km
                kept.append(cands[o])
                if o >= len(head):
                    method = "mp16"
                else:
                    method = (head[o].method or "auto") + ("+mp16" if w else "")
                out.append(Guess(float(cands[o][0]), float(cands[o][1]), float(scores[o]), method=method))
            total = sum(g.prob for g in out) or 1.0
            for g in out:
                g.prob /= total
            results.append((out + guesses[s.guesses:])[:top_k])
        return results

    def predict_path(self, path: str | Path, top_k: int = 5):
        from PIL import Image

        with Image.open(path) as im:
            return self.predict([im], top_k)[0]
