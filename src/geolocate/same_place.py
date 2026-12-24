"""Combine several photos of the same place into one better guess.

One photo of a road can look like many places. Four photos of the same road
rarely look like the same *wrong* place: each photo's mistakes point in
different directions, while its right answers all point to the same spot.

How it works
------------
1. Every photo goes through the default `auto` method (router.py), which gives
   a cloud of weighted candidate points: its 64 most similar street photos
   (street-level photos) or GeoCLIP's top 1000 points reranked by StreetCLIP
   (everyday photos). Weights sum to 1 per photo.
2. Each photo's cloud becomes a "support" score for any point x on Earth:
   how much of the photo's weight lies within `radius_km` of x, plus a small
   share (`broad_weight`) that decays slowly with distance, so a photo that
   only knows the country or region still helps.
3. The combined score of x multiplies the photos' supports (adds their logs),
   like asking "how well does x fit photo 1 AND photo 2 AND ...":

       score(x) = sum over photos of log(floor + support_photo(x))

   `floor` is what makes this safe for photos that don't fit: a photo of
   somewhere else (or a close-up of a cup) has support ~0 everywhere near the
   true place, but `log(floor + 0)` is the same for every such x, so the photo
   simply stops having a say instead of vetoing the right answer.
4. The best x among all photos' candidate points is the guess. Each photo's
   agreement is its support at the guess divided by its best support anywhere.

EXIF GPS: if any photo carries GPS, the guess is restricted to those positions
(they are exact) and the other photos are only checked against them.

Settings were tuned on separate photos from the ones results are reported on:
see scripts/eval_same_place.py and results/same_place/.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .calibration import calibrate
from .retrieval import EARTH_RADIUS_KM, VoteSettings

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"}


@dataclass(frozen=True)
class FuseSettings:
    radius_km: float = 25.0  # candidate points this close count as the same place
    broad_km: float = 250.0  # distance scale of the slow-decaying "same region" share
    broad_weight: float = 0.1  # how much the region-level share counts vs the 25 km one
    floor: float = 0.001  # below this support, a photo stops having a say (outlier safety)


DEFAULT_SETTINGS = FuseSettings()

# Agreement labels shown to the user, from a photo's support at the combined
# guess relative to its own best spot.
FITS, PARTLY, DOES_NOT_FIT = "fits", "partly fits", "doesn't fit"


@dataclass
class Evidence:
    """One photo's candidate points and their weights (summing to 1)."""

    latlon: np.ndarray  # (N, 2)
    weight: np.ndarray  # (N,)
    method: str  # "retrieval", "streetclip", "mp16" or "exif"


@dataclass
class PhotoFit:
    image: str
    method: str
    own_lat: float  # where this photo alone points
    own_lon: float
    km_from_guess: float
    agreement: float  # 0..1: support at the combined guess / its own best support
    verdict: str  # FITS, PARTLY or DOES_NOT_FIT
    own_place: str | None = None


@dataclass
class SamePlaceGuess:
    lat: float
    lon: float
    confidence: float  # chance of being within 25 km (calibration.py)
    source: str  # "combined" or "exif"
    photos: list[PhotoFit]
    alternatives: list[dict] = field(default_factory=list)
    place: object | None = None
    evidence_share: float = 1.0  # share of the evidence within 25 km; `confidence` is this, calibrated

    @property
    def map_url(self) -> str:
        from .geo import map_link

        return map_link(self.lat, self.lon)


def cross_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Great-circle distances (len(a), len(b)) between two sets of (lat, lon) rows, in km."""
    pa, pb = np.radians(np.asarray(a, np.float64)), np.radians(np.asarray(b, np.float64))
    la, lb = pa[:, 0:1], pb[None, :, 0]
    h = np.sin((lb - la) / 2) ** 2 + np.cos(la) * np.cos(lb) * np.sin((pb[None, :, 1] - pa[:, 1:2]) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def street_evidence(latlon: np.ndarray, sims: np.ndarray, vote: VoteSettings = VoteSettings()) -> Evidence:
    """Nearest street photos -> weights, exactly as retrieval.vote weighs them."""
    w = np.exp((sims - sims.max()) / vote.temperature)
    return Evidence(np.asarray(latlon, np.float64), w / w.sum(), "retrieval")


def everyday_evidence(latlon: np.ndarray, probs: np.ndarray) -> Evidence:
    p = np.asarray(probs, np.float64)
    return Evidence(np.asarray(latlon, np.float64), p / p.sum(), "streetclip")


def mp16_evidence(cands: np.ndarray, scores: np.ndarray, auto: Evidence | None = None, share: float = 1.0) -> Evidence:
    """An everyday photo's candidates from the MP16 reranker (mp16.py), weights from its scores.

    share < 1 mixes in the photo's plain auto cloud with weight 1 - share."""
    w = np.asarray(scores, np.float64)
    ev = Evidence(np.asarray(cands, np.float64), w / w.sum(), "mp16")
    if auto is None or share >= 1:
        return ev
    return Evidence(np.concatenate([ev.latlon, auto.latlon]), np.concatenate([share * ev.weight, (1 - share) * auto.weight]), "mp16")


def support(ev: Evidence, d_km: np.ndarray, s: FuseSettings) -> np.ndarray:
    """Support of each point for one photo. d_km: (points, len(ev.latlon)) distances."""
    k = (d_km < s.radius_km).astype(np.float64)
    if s.broad_weight:
        k = k + s.broad_weight * np.exp(-d_km / s.broad_km)
    return k @ ev.weight


def fuse(evidence: list[Evidence], s: FuseSettings = DEFAULT_SETTINGS, top_k: int = 5, must=None, prior=None):
    """Combine photos. Returns (points, scores, supports, picks).

    points: (M, 2) all candidate points; scores: (M,) combined log-score;
    supports: (photos, M); picks: [(point index, confidence)], best first, each
    at least radius_km from the earlier ones.
    must: optional boolean mask (M,) of points allowed as the best guess (EXIF).
    prior: optional function (M, 2) points -> (M,) log odds factors from outside the
    photos (trips.py). It decides between candidates; the returned confidences still
    count the photos' evidence only.
    """
    points = np.concatenate([e.latlon for e in evidence])
    sup = np.stack([support(e, cross_km(points, e.latlon), s) for e in evidence])
    score = np.log(s.floor + sup).sum(0)
    return points, score, sup, pick(points, score, s.radius_km, top_k, must, prior=prior)


def pick(points, score, radius_km, top_k, must=None, shortlist: int = 1000, prior=None):
    """Greedy distinct guesses: the best-scoring point, then the best one at least
    radius_km away, and so on. Confidence = share of exp(score) mass within radius_km.

    Only the `shortlist` best-scoring points (plus any `must` points) are
    considered, which keeps the distance matrix small with many photos.
    With a prior, the order comes from score + prior, the confidence from score alone.
    """
    order = score if prior is None else score + prior(points)
    mass = np.exp(score - score.max())
    keep = np.argsort(-order, kind="stable")[:shortlist]
    if must is not None:
        keep = np.union1d(keep, np.flatnonzero(must))
    near = cross_km(points[keep], points[keep]) < radius_km
    m = mass[keep]
    alive = np.ones(len(keep), bool)
    allowed = alive if must is None else np.asarray(must, bool)[keep]
    out = []
    while (alive & allowed).any() and len(out) < top_k:
        i = int(np.argmax(np.where(alive & allowed, order[keep], -np.inf)))
        out.append((int(keep[i]), float(near[i] @ (m * alive) / mass.sum())))
        alive &= ~near[i]
        allowed = alive  # alternatives may be anywhere
    return out


def verdict(agreement: float) -> str:
    return FITS if agreement >= 0.5 else PARTLY if agreement >= 0.1 else DOES_NOT_FIT


def expand_paths(paths) -> list[str]:
    """Files as given; folders expand to the images inside them (sorted)."""
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(str(f) for f in p.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
        else:
            out.append(str(p))
    return out


METHODS = ("auto", "mp16")


class SamePlaceLocator:
    """Runs the `auto` method on each photo and fuses the results.

    method="mp16": photos the router calls everyday photos take their candidates
    from the MP16 lookup and its learned reranker (mp16.py) instead; street
    photos keep auto. The MP16 search runs once for all photos. mp16_share: weight of
    the reranker's candidates in each everyday photo's evidence, the rest staying on
    the plain auto cloud (0.5 was the better of the two settings tried, 0.5 and 1.0,
    in scripts/eval_place_mp16.py).

    fill: how photos with grey person masks (masking.py) are shown to the models
    (mask_fill.py). Photos without such masks are used as they are."""

    def __init__(self, settings: FuseSettings = DEFAULT_SETTINGS, batch_size: int = 8, method: str = "auto",
                 mp16_share: float = 0.5, fill: str | None = None):
        from .mask_fill import DEFAULT_FILL, FILLS
        from .router import AutoLocator

        fill = fill or DEFAULT_FILL
        if fill not in FILLS:
            raise ValueError(f"unknown fill {fill!r}")
        self.fill = fill

        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}")
        self.auto = AutoLocator()
        self.mp16 = None
        if method == "mp16":
            from .mp16 import MP16Locator

            self.mp16 = MP16Locator(auto=self.auto)
        self.settings, self.batch_size, self.method, self.mp16_share = settings, batch_size, method, mp16_share

    def evidence(self, images) -> list[Evidence]:
        """One Evidence per photo. A masked photo shown as several views (fill "crops")
        gets the views' candidates together, each view's weights scaled by its share."""
        if self.fill == "grey":
            return self._evidence(images)
        from .mask_fill import fill_batch

        views, weights, owner = fill_batch(images, self.fill)
        per_view = self._evidence(views)
        out = []
        for n in range(len(images)):
            ks = np.flatnonzero(owner == n)
            if len(ks) == 1:
                out.append(per_view[ks[0]])
                continue
            main = per_view[ks[np.argmax(weights[ks])]]
            out.append(Evidence(np.concatenate([per_view[k].latlon for k in ks]),
                                np.concatenate([weights[k] * per_view[k].weight for k in ks]), main.method))
        return out

    def _evidence(self, images) -> list[Evidence]:
        from .rerank import rerank
        from .router import street_probability

        auto, out = self.auto, []
        everyday: dict = {}  # photo index -> (auto's top guesses, probs, StreetCLIP country probs), for mp16
        for start in range(0, len(images), self.batch_size):
            ims = images[start : start + self.batch_size]
            queries, pooled = auto.street.embed(ims, with_pooled=True)
            is_street = street_probability(pooled.numpy(), auto.w, auto.b) >= auto.threshold
            batch: list = [None] * len(ims)
            s_idx = [i for i, st in enumerate(is_street) if st]
            e_idx = [i for i, st in enumerate(is_street) if not st]
            if s_idx:
                idx, sims = auto.street.search([q[s_idx] for q in queries])
                for i, row, sim in zip(s_idx, idx, sims):
                    batch[i] = street_evidence(auto.street.coords[row], sim, auto.street.settings)
            if e_idx:
                ev = auto.everyday
                ti, tp, cp = ev.predict_raw([ims[i] for i in e_idx])
                gallery = ev.geo._gallery.cpu().numpy()
                for i, a, b, c in zip(e_idx, ti, tp, cp):
                    new_idx, new_p = rerank(a, b, c, ev.cc_idx, ev.weights)
                    batch[i] = everyday_evidence(gallery[new_idx], new_p)
                    everyday[start + i] = (gallery[new_idx[:5]], new_p[:5], c)
            out += batch
        if self.mp16 is not None and everyday:
            idx = sorted(everyday)
            rows, sims = self.mp16.neighbours([images[i] for i in idx])  # one search for all everyday photos
            for i, r, s in zip(idx, rows, sims):
                head_ll, head_p, cp = everyday[i]
                cands, scores, _, _ = self.mp16.rank(head_ll, head_p, r, s, street=False, country_p=cp)
                out[i] = mp16_evidence(cands, scores, out[i], self.mp16_share)
        return out

    def locate(self, paths, top_k: int = 5, use_exif: bool = True, geocode: bool = True) -> SamePlaceGuess:
        from PIL import Image

        from .exif import read_gps

        paths = expand_paths(paths)
        if not paths:
            raise ValueError("no images given")
        gps = {p: read_gps(p) if use_exif else None for p in paths}
        model_paths = [p for p in paths if not gps[p]]
        images = [Image.open(p) for p in model_paths]
        try:
            model_ev = dict(zip(model_paths, self.evidence(images)))
            masked = [masked_share(im) for im in images]
        finally:
            for im in images:
                im.close()
        evidence = [
            Evidence(np.array([gps[p]], np.float64), np.ones(1), "exif") if gps[p] else model_ev[p] for p in paths
        ]
        return describe(paths, evidence, self.settings, top_k, geocode,
                        masked_fraction=float(np.mean(masked)) if masked else 0.0)


def masked_share(image) -> float:
    """Part of the photo hidden by grey person masks (0 for a normal photo)."""
    try:
        from .mask_fill import grey_mask

        return float(grey_mask(image).mean())
    except ImportError:  # scipy is only needed for masked collections
        return 0.0


def describe(paths, evidence, s: FuseSettings, top_k: int = 5, geocode: bool = True,
             masked_fraction: float = 0.0, prior=None) -> SamePlaceGuess:
    """Fuse and turn the result into a SamePlaceGuess with per-photo agreement.

    masked_fraction: mean part of the photos hidden by person masks. It lowers the
    confidence (calibration.py) and never moves the guess."""
    must = np.concatenate([np.full(len(e.weight), e.method == "exif") for e in evidence])
    points, _, sup, picks = fuse(evidence, s, top_k, must if must.any() else None, prior)
    best = picks[0][0]
    photos = []
    for p, e, row in zip(paths, evidence, sup):
        own = int(np.argmax(row))
        agreement = float(row[best] / row[own]) if row[own] > 0 else 0.0
        photos.append(
            PhotoFit(
                image=p,
                method=e.method,
                own_lat=float(points[own, 0]),
                own_lon=float(points[own, 1]),
                km_from_guess=float(cross_km(points[[own]], points[[best]])[0, 0]),
                agreement=agreement,
                verdict=verdict(agreement),
            )
        )
    share = min(picks[0][1], 1.0)
    conf = share if must.any() else calibrate(share, masked_fraction)
    scale = min(1.0, conf / share) if share > 0 else 1.0  # the other guesses shrink along
    g = SamePlaceGuess(
        float(points[best, 0]),
        float(points[best, 1]),
        confidence=conf,
        evidence_share=share,
        source="exif" if must.any() else "combined",
        photos=photos,
        alternatives=[
            {"lat": float(points[i, 0]), "lon": float(points[i, 1]), "prob": c * scale}
            for i, c in sorted(picks[1:], key=lambda x: -x[1])
        ],
    )
    if geocode:
        from .geo import reverse_geocode

        g.place = reverse_geocode(g.lat, g.lon)
        for a in g.alternatives:
            a["place"] = str(reverse_geocode(a["lat"], a["lon"]))
        for ph in photos:
            ph.own_place = str(reverse_geocode(ph.own_lat, ph.own_lon))
    return g


_locators: dict = {}


def locate_same_place(paths, top_k: int = 5, use_exif: bool = True, geocode: bool = True, method: str = "auto",
                      fill: str | None = None) -> SamePlaceGuess:
    """Best guess of the one place where all photos in `paths` (files or folders) were taken."""
    key = (method, fill)
    if key not in _locators:
        _locators[key] = SamePlaceLocator(method=method, fill=fill)
    return _locators[key].locate(paths, top_k, use_exif, geocode)


def main(argv: list[str] | None = None) -> None:
    """Command line: `geolocate-place photo1.jpg photo2.jpg ...` or `geolocate-place folder/`."""
    import argparse
    import json
    from dataclasses import asdict

    ap = argparse.ArgumentParser(
        description="Guess the one place where several photos were taken, using all of them together."
    )
    ap.add_argument("images", nargs="+", help="image files or folders of images, all from the same place")
    ap.add_argument("-k", "--top-k", type=int, default=5, help="number of guesses to show")
    ap.add_argument("--ignore-exif", action="store_true", help="skip GPS metadata, always use the model")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    ap.add_argument("--method", choices=METHODS, default="auto",
                    help="auto (default), or mp16: everyday photos use the Flickr lookup with its learned reranker "
                         "(needs scripts/download_mp16.py and scripts/build_mp16_compact.py)")
    from .mask_fill import DEFAULT_FILL, FILLS

    ap.add_argument("--fill", choices=FILLS, default=DEFAULT_FILL,
                    help="how photos whose people were masked with solid grey (geolocate-collection) are shown "
                         "to the models; photos without grey masks are not changed (see results/mask_fill)")
    args = ap.parse_args(argv)

    g = locate_same_place(args.images, top_k=args.top_k, use_exif=not args.ignore_exif, method=args.method,
                          fill=args.fill)
    if args.json:
        d = asdict(g)
        d["place"] = str(g.place) if g.place else None
        d["map_url"] = g.map_url
        print(json.dumps(d, ensure_ascii=False, indent=2))
        return
    n = len(g.photos)
    how = "pinned by photo GPS metadata" if g.source == "exif" else f"confidence {g.confidence:.1%}"
    print(f"\nCombined guess from {n} photo{'s' * (n != 1)}:")
    print(f"  {g.lat:.5f}, {g.lon:.5f}  ({how})")
    if g.place:
        print(f"  Near: {g.place}")
    print(f"  Map:  {g.map_url}")
    if g.alternatives:
        print("  Other guesses:")
        for i, a in enumerate(g.alternatives, 2):
            print(f"    {i}. {a['lat']:.4f}, {a['lon']:.4f}  {a['prob']:.1%}  {a.get('place', '')}")
    print("\n  Each photo on its own:")
    for ph in g.photos:
        print(f"    {Path(ph.image).name}: {ph.verdict} ({ph.agreement:.0%} agreement)")
        print(f"      alone it points to {ph.own_place or f'{ph.own_lat:.4f}, {ph.own_lon:.4f}'}, {ph.km_from_guess:,.0f} km away")
    odd = [Path(ph.image).name for ph in g.photos if ph.verdict == DOES_NOT_FIT]
    if odd and len(odd) < n:
        print(f"\n  Didn't fit the others, so they had little say: {', '.join(odd)}.")
        print("  Either they are from somewhere else, or the model misread them.")


if __name__ == "__main__":
    main()
