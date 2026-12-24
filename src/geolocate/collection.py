"""Find where the photos in a collection of documents were taken.

`geolocate-collection docs/ -o out/` takes PDFs (and/or loose images) and:

1. **Extracts** every embedded photo (PyMuPDF), dropping icons, blank pages
   and exact repeats (a repeat found in another document is kept as a second
   source of the same photo, which links the documents).
2. **Masks every person** (masking.py) before anything is written. Only the
   masked copy is ever saved, embedded or shown. Faces are not used for
   anything: the tool locates places, not people.
3. **Reads text** for location clues (doc_clues.py): the PDF text layer, OCR
   for scanned pages, and optionally the text inside photos (photo_text.py:
   labels, signs). Only place names, countries, dates and a count of
   address-like strings are kept, never the text itself.
4. **Groups photos of the same place**, across documents, by place-recognition
   similarity (MegaLoc, megaloc.py) with average-linkage clustering. Photos on
   neighbouring pages of one document get a small bonus, since they are often
   from the same visit.
5. **Geolocates each group** with the existing models: every photo's
   candidate points (method `auto`, or `mp16` for the Flickr lookup) plus the
   text clues of the group's pages are fused as in geolocate-place
   (same_place.py), where a photo or clue that fits nowhere near the others
   simply loses its say.
6. **Reports** a city-level guess and confidence per group (report.md,
   groups.json) and a contact sheet of masked photos per group.

Each step caches its results in the output folder, so a re-run (for example
with another grouping threshold) only redoes what changed. Output stays at
city level on purpose: coordinates are rounded to 0.1 degree (~10 km) and
street addresses from the text are counted, never written out.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .doc_clues import TextClues, read_clues, text_evidence
from .exif import read_date
from .same_place import IMAGE_SUFFIXES, Evidence, FuseSettings, describe

COORD_DECIMALS = 1  # city level: 0.1 degree is ~11 km


@dataclass(frozen=True)
class CollectionSettings:
    min_side: int = 256  # smaller embedded images are icons, logos, stamps
    min_std: float = 6.0  # flatter images are blank or redacted pages
    group_threshold: float = 0.5  # MegaLoc cosine similarity to join a group (average linkage)
    neighbour_bonus: float = 0.05  # added to the similarity of photos on adjacent pages
    page_window: int = 2  # text this many pages away still counts for a photo (at half weight)
    doc_weight: float = 0.25  # weight of the rest of the document's text
    ocr_min_chars: int = 40  # OCR a page when its text layer has fewer characters
    merge_agreement: float = 0.25  # neighbouring scenes join when both support the joint guess this much
    photo_page_gap: bool = False  # count the joining gap in pages that hold a kept photo (pages with no
    # photo or only a blank one don't count), up to twice the gap in plain pages


@dataclass
class Photo:
    id: str
    file: str  # masked copy, relative to the output folder
    sources: list[dict]  # [{"doc": name, "page": 1-based page or None}]
    size: tuple[int, int]
    people: int
    masked_fraction: float
    text_clues: dict = field(default_factory=dict)  # clues read inside the photo (TextClues json)
    taken: str | None = None  # day from the EXIF data of a loose image, YYYY-MM-DD


# --- 1-3. Extraction, masking, text -------------------------------------------------


def find_inputs(paths) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES | {".pdf"})
        else:
            out.append(p)
    return out


def pdf_images(doc, page, min_side: int):
    """PIL images embedded on one PDF page, large enough to be photos."""
    import pymupdf
    from PIL import Image

    seen = set()
    for info in page.get_images(full=True):
        xref = info[0]
        if xref in seen or min(info[2], info[3]) < min_side:
            continue
        seen.add(xref)
        try:
            pix = pymupdf.Pixmap(doc, xref)
            if pix.colorspace is None or pix.colorspace.n not in (1, 3) or pix.alpha:
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            yield Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        except Exception:  # broken or exotic image streams: skip rather than stop
            continue


def fingerprint(image) -> str:
    """Same picture, any size or compression -> same key (16x16 grey, quantised)."""
    small = np.asarray(image.convert("L").resize((16, 16)), np.uint8) // 32
    return hashlib.sha1(small.tobytes()).hexdigest()[:16]


def page_text(page, ocr, min_chars: int) -> str:
    text = page.get_text()
    if ocr is not None and len(text.strip()) < min_chars:
        from PIL import Image

        pix = page.get_pixmap(dpi=200)
        text += "\n" + ocr.read(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    return text


def open_pdf(path):
    """A PDF from disk, or from memory (an io.BytesIO such as bulk.InMemoryDoc), never written out."""
    import pymupdf

    if isinstance(path, io.BytesIO):
        return pymupdf.open(stream=path.getvalue(), filetype="pdf")
    return pymupdf.open(path)


def extract(inputs, out: Path, masker, s: CollectionSettings, ocr=None, photo_reader=None, log=print):
    """Steps 1-3. Writes out/photos/*.jpg (masked) and out/manifest.json."""
    from PIL import Image

    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        done = set(m["docs"])
    else:
        m, done = {"docs": [], "photos": [], "pages": {}, "skipped": 0}, set()
    by_fp = {p["fingerprint"]: p for p in m["photos"]}
    (out / "photos").mkdir(parents=True, exist_ok=True)

    def add(image, doc_name, page_no, taken=None):
        arr = np.asarray(image.convert("L"), np.float32)
        if arr.std() < s.min_std:
            m["skipped"] += 1
            return
        fp = fingerprint(image)
        src = {"doc": doc_name, "page": page_no}
        if fp in by_fp:  # the same photo again (often in another document)
            by_fp[fp]["sources"].append(src)
            return
        r = masker.mask(image)  # nothing unmasked is ever written
        pid = f"{len(m['photos']) + 1:05d}"
        name = f"photos/{pid}.jpg"
        r.image.save(out / name, quality=90)
        clues = TextClues()
        if photo_reader is not None:
            clues = read_clues(photo_reader.read(r.image))
        rec = {"id": pid, "file": name, "sources": [src], "size": list(image.size), "people": r.people,
               "masked_fraction": round(r.masked_fraction, 4), "fingerprint": fp, "text_clues": clues.to_json()}
        if taken:
            rec["taken"] = taken
        m["photos"].append(rec)
        by_fp[fp] = rec

    for path in inputs:
        key = path.name
        if key in done:
            continue
        log(f"  {key}")
        if path.suffix.lower() == ".pdf":
            doc = open_pdf(path)
            pages = {}
            for page in doc:
                no = page.number + 1
                n_before = len(m["photos"]) + m["skipped"]
                for im in pdf_images(doc, page, s.min_side):
                    add(im, key, no)
                has_photo = len(m["photos"]) + m["skipped"] > n_before
                # OCR only scanned text pages; text inside photos is --photo-text's job
                c = read_clues(page_text(page, None if has_photo else ocr, s.ocr_min_chars))
                if not c.empty:
                    pages[str(no)] = c.to_json()
            m["pages"][key] = pages
            doc.close()  # Windows can't delete a file that is still open
        else:
            with Image.open(path) as im:
                add(im.convert("RGB"), key, None, read_date(im))
        m["docs"].append(key)
        manifest_path.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")  # resume point per document
    return m


# --- 4. Grouping ---------------------------------------------------------------------


def fill_suffix(fill: str) -> str:
    """Cache-name suffix: none for grey, the old behaviour, so old caches stay valid."""
    return "" if fill == "grey" else f"_{fill}"


def embed_photos(m, out: Path, embedder=None, fill: str = "grey") -> np.ndarray:
    """MegaLoc descriptors of the masked photos, cached in out/cache/megaloc[_<fill>].npz.

    With a fill other than grey (mask_fill.py), a photo shown as several views gets
    the weighted mean of its views' descriptors, normalised again."""
    from PIL import Image

    cache = out / "cache" / f"megaloc{fill_suffix(fill)}.npz"
    ids = [p["id"] for p in m["photos"]]
    have = {}
    if cache.exists():
        z = np.load(cache)
        have = dict(zip(z["ids"].tolist(), z["vecs"]))
    todo = [p for p in m["photos"] if p["id"] not in have]
    if todo:
        if embedder is None:
            from .megaloc import MegaLocEmbedder

            embedder = MegaLocEmbedder()
        from .mask_fill import fill_batch

        for i in range(0, len(todo), 16):
            ims = [Image.open(out / p["file"]).convert("RGB") for p in todo[i : i + 16]]
            views, weights, owner = fill_batch(ims, fill)
            vecs = np.asarray(embedder.embed(views), np.float32)
            for n, p in enumerate(todo[i : i + 16]):
                v = (weights[owner == n, None] * vecs[owner == n]).sum(0)
                have[p["id"]] = (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float32)
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache, ids=np.array(list(have)), vecs=np.stack(list(have.values())))
    return np.stack([have[i] for i in ids]) if ids else np.zeros((0, 1), np.float32)


def adjacency(photos) -> np.ndarray:
    """1 where two photos sit on the same or adjacent pages of one document."""
    n = len(photos)
    a = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            for x in photos[i]["sources"]:
                for y in photos[j]["sources"]:
                    if x["doc"] == y["doc"] and x["page"] and y["page"] and abs(x["page"] - y["page"]) <= 1:
                        a[i, j] = a[j, i] = 1
    return a


def group(vecs: np.ndarray, photos, s: CollectionSettings) -> list[list[int]]:
    """Average-linkage clusters of photo indices, largest first."""
    n = len(vecs)
    if n == 0:
        return []
    if n == 1:
        return [[0]]
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    sim = vecs @ vecs.T + s.neighbour_bonus * adjacency(photos)
    d = np.clip(1 - sim, 0, 2)
    np.fill_diagonal(d, 0)
    labels = fcluster(linkage(squareform(d, checks=False), "average"), 1 - s.group_threshold, "distance")
    groups: dict[int, list[int]] = {}
    for i, l in enumerate(labels):
        groups.setdefault(int(l), []).append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def group_text(m, members, s: CollectionSettings) -> TextClues:
    """Text clues for a group: inside its photos, on its pages, near them, in its documents."""
    total = TextClues()
    near: dict[tuple[str, int], float] = {}
    docs = set()
    for p in members:
        total += TextClues.from_json(p["text_clues"])
        for src in p["sources"]:
            docs.add(src["doc"])
            if src["page"] is None:
                continue
            for off in range(-s.page_window, s.page_window + 1):
                k = (src["doc"], src["page"] + off)
                near[k] = max(near.get(k, 0), 1.0 if off == 0 else 0.5)
    for (doc, page), w in near.items():
        if c := m["pages"].get(doc, {}).get(str(page)):
            total += TextClues.from_json(c).scaled(w)
    if s.doc_weight:
        for doc in docs:
            for page, c in m["pages"].get(doc, {}).items():
                if (doc, int(page)) not in near:
                    total += TextClues.from_json(c).scaled(s.doc_weight)
    return total


def group_dates(m, members, s: CollectionSettings) -> list:
    """Possible dates of a group's photos for trips.py: [((first day, last day), weight)].

    A date in the photo's metadata or inside the photo counts fully, one on its page half (it
    may be the date of the letter around it) and one on a nearby page a quarter. Dates in the
    rest of the document are ignored."""
    from .trips import parse_dates

    best: dict = {}

    def add(texts, w):
        for t in texts:
            for span in parse_dates(t):
                best[span] = max(best.get(span, 0), w)

    for p in members:
        if p.get("taken"):
            add([p["taken"]], 1.0)
        add(p["text_clues"].get("dates", {}), 1.0)
        for src in p["sources"]:
            if src["page"] is None:
                continue
            for off in range(-s.page_window, s.page_window + 1):
                if c := m["pages"].get(src["doc"], {}).get(str(src["page"] + off)):
                    add(c["dates"], 0.5 if off == 0 else 0.25)
    return sorted(best.items())


def photo_features(m, out: Path, encoder=None) -> dict[str, np.ndarray]:
    """CLIP features of the masked photos for season.py, cached in out/cache/clip.npz."""
    from PIL import Image

    cache = out / "cache" / "clip.npz"
    have = {}
    if cache.exists():
        z = np.load(cache)
        have = dict(zip(z["ids"].tolist(), z["x"].astype(np.float32)))
    todo = [p for p in m["photos"] if p["id"] not in have]
    if todo:
        if encoder is None:
            from .season import ClipFeatures

            encoder = ClipFeatures()
        for i in range(0, len(todo), 16):
            part = todo[i : i + 16]
            have |= zip([p["id"] for p in part], encoder([Image.open(out / p["file"]).convert("RGB") for p in part]))
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache, ids=np.array(list(have)), x=np.stack(list(have.values())).astype(np.float16))
    return have


# --- 5. Geolocation ------------------------------------------------------------------


# Evidence cache file per method. Bump the name when a method's evidence changes, so an
# old cache is never reused by mistake (mp16 v1 took MP16Locator's top 20 for every photo).
EVIDENCE_CACHE = {"auto": "evidence_auto.npz", "mp16": "evidence_mp16v2.npz"}


def photo_evidence(m, out: Path, method: str, log=print, fill: str = "grey") -> dict[str, Evidence]:
    """Candidate points per photo, cached in out/cache/ (EVIDENCE_CACHE).

    Both methods use geolocate-place's evidence (SamePlaceLocator), so the two tools
    behave the same: with "mp16", everyday photos mix the MP16 reranker's candidates
    half and half with auto's broad cloud, and street photos keep auto."""
    from PIL import Image

    if method not in EVIDENCE_CACHE:
        raise ValueError(f"unknown method {method!r}")
    name = EVIDENCE_CACHE[method]
    cache = out / "cache" / name.replace(".npz", f"{fill_suffix(fill)}.npz")
    have: dict[str, Evidence] = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        for pid, ll, w, kind in zip(z["ids"], z["latlon"], z["weight"], z["kind"]):
            have[str(pid)] = Evidence(ll, w, str(kind))
    todo = [p for p in m["photos"] if p["id"] not in have]
    if todo:
        log(f"Geolocating {len(todo)} photos with method {method!r}...")
        images = [Image.open(out / p["file"]).convert("RGB") for p in todo]
        from .same_place import SamePlaceLocator

        evs = SamePlaceLocator(method=method, fill=fill).evidence(images)
        for p, e in zip(todo, evs):
            have[p["id"]] = e
        cache.parent.mkdir(exist_ok=True)
        ids = list(have)
        obj = lambda xs: np.array(xs + [None], dtype=object)[:-1]  # ragged arrays
        np.savez(cache, ids=np.array(ids), latlon=obj([have[i].latlon for i in ids]),
                 weight=obj([have[i].weight for i in ids]), kind=np.array([have[i].method for i in ids]))
    return have


def pool(evs: list[Evidence], keep: int = 400) -> Evidence:
    """Photos of one view as a single mixture of their candidate points.

    Near-identical photos (a burst of the same scene) are one observation, not
    several: fusing them as independent photos would multiply the same mistake
    into false certainty. So photos are averaged within a scene, and only
    different scenes (and the text) are fused as independent evidence."""
    if len(evs) == 1:
        return evs[0]
    ll = np.concatenate([e.latlon for e in evs])
    w = np.concatenate([e.weight / len(evs) for e in evs])
    top = np.argsort(-w)[:keep]
    kinds = {e.method for e in evs}
    return Evidence(ll[top], w[top] / w[top].sum(), kinds.pop() if len(kinds) == 1 else "mixed")


def confidence_label(conf: float, fit_share: float, n_scenes: int, n_photos: int, has_text: bool) -> str:
    """"high" needs two different views (scenes), or a view and matching text, to agree.
    One photo alone is never more than "low": the models are often confidently wrong."""
    if conf >= 0.5 and fit_share >= 0.5 and (n_scenes >= 2 or has_text):
        return "high"
    if conf >= 0.3 and fit_share >= 0.5 and n_photos >= 2:
        return "medium"
    return "low"


TEXT = "(document text)"


def locate_group(scenes, evidence: dict[str, Evidence], clues: TextClues, fuse: FuseSettings, trips=None,
                 dates=(), season=None):
    """scenes: list of member lists (photos of one view). Returns the group's location dict.

    trips (trips.TripPrior), the group's dates and season (season.SeasonReading) only choose between the places the photos
    and text already suggest. The confidence and label count the photos and text alone, so a
    guess that was moved by a trip record shows the lower support it really has."""
    names = [",".join(p["id"] for p in sc) for sc in scenes]
    evs = [pool([evidence[p["id"]] for p in sc]) for sc in scenes]
    if (t := text_evidence(clues)) is not None:
        names.append(TEXT)
        evs.append(t)
    masked = float(np.mean([p.get("masked_fraction", 0.0) for sc in scenes for p in sc]))
    g = describe(names, evs, fuse, top_k=3, geocode=True, masked_fraction=masked,
                 prior=None if trips is None else lambda pts: trips(pts, dates, season))
    views = [ph for ph in g.photos if ph.image != TEXT]
    fit_share = sum(ph.verdict == "fits" for ph in views) / max(len(views), 1)
    text_fit = next((ph.verdict for ph in g.photos if ph.image == TEXT), None)
    n_photos = sum(len(sc) for sc in scenes)
    r = lambda x: round(x, COORD_DECIMALS)
    extra = {}
    if trips is not None:
        from .same_place import cross_km

        plain = describe(names, evs, fuse, top_k=1, geocode=True, masked_fraction=masked)
        moved = float(cross_km([[plain.lat, plain.lon]], [[g.lat, g.lon]])[0, 0]) > fuse.radius_km
        extra["trips"] = {"support": trips.explain(g.lat, g.lon, dates, season), "moved": moved,
                          "without": str(plain.place) if plain.place else None}
    return {
        "lat": r(g.lat), "lon": r(g.lon), "place": str(g.place) if g.place else None,
        "country": g.place.country if g.place else None,
        "confidence": round(g.confidence, 3),
        "evidence_share": round(g.evidence_share, 3),
        "masked_fraction": round(masked, 3),
        "label": confidence_label(g.confidence, fit_share, len(scenes), n_photos, text_fit == "fits"),
        "views_fitting": round(fit_share, 3),
        "text_clues_fit": text_fit,
        "alternatives": [{"lat": r(a["lat"]), "lon": r(a["lon"]), "place": a.get("place"),
                          "confidence": round(a["prob"], 3)} for a in g.alternatives],
        "per_view": [{"photos": ph.image.split(","), "verdict": ph.verdict, "alone": ph.own_place} for ph in views],
        **extra,
    }


def photo_page_rank(photos) -> dict[tuple[str, int], int]:
    """Position of each page among the pages of its document that hold a kept photo."""
    pages: dict[str, set] = {}
    for p in photos:
        for src in p["sources"]:
            if src["page"]:
                pages.setdefault(src["doc"], set()).add(src["page"])
    return {(d, pg): r for d, ps in pages.items() for r, pg in enumerate(sorted(ps))}


def page_spans(members, rank=None) -> dict[str, tuple[int, int]]:
    """First and last page per document; with `rank` (photo_page_rank), counted in photo pages."""
    spans: dict[str, tuple[int, int]] = {}
    for p in members:
        for src in p["sources"]:
            if src["page"]:
                x = rank[(src["doc"], src["page"])] if rank is not None else src["page"]
                lo, hi = spans.get(src["doc"], (x, x))
                spans[src["doc"]] = (min(lo, x), max(hi, x))
    return spans


def touching(a, b, gap: int = 2, rank=None) -> bool:
    """Do two sets of photos sit on neighbouring pages of the same document?

    With `rank` (photo_page_rank), the gap is counted in pages that hold a kept photo,
    and the plain page gap may be at most twice `gap`."""

    def near(sa, sb, g):
        return any(d in sb and sa[d][0] - g <= sb[d][1] and sb[d][0] - g <= sa[d][1] for d in sa)

    if rank is None:
        return near(page_spans(a), page_spans(b), gap)
    return near(page_spans(a, rank), page_spans(b, rank), gap) and near(page_spans(a), page_spans(b), 2 * gap)


def merge_scenes(scenes, photos, evidence, s: CollectionSettings) -> list[list[int]]:
    """Join visual scenes into places.

    MegaLoc only joins photos that show the same view. A garden, a facade and a
    pool of one house are different views, but in a document they usually sit
    next to each other. Two scenes on neighbouring pages are joined when their
    evidence is compatible: fused together, each scene still gives the joint
    guess at least `merge_agreement` of the support of its own best spot.
    Scenes with no location signal (floors, close-ups) fit nowhere and stay
    apart; the report lists them as "next to" their neighbours instead.
    """
    from .same_place import fuse

    def pooled(idx):
        return pool([evidence[photos[i]["id"]] for i in idx])

    cache: dict = {}

    def compatible(a, b):
        key = (tuple(a), tuple(b))
        if key not in cache:
            _, _, sup, picks = fuse([pooled(a), pooled(b)], FuseSettings(), top_k=1)
            best = picks[0][0]
            cache[key] = bool((sup[:, best] >= s.merge_agreement * sup.max(1)).all())
        return cache[key]

    rank = photo_page_rank(photos) if s.photo_page_gap else None
    places = [list(idx) for idx in scenes]
    changed = True
    while changed:  # greedy: keep joining the first compatible neighbouring pair
        changed = False
        for a in range(len(places)):
            for b in range(a + 1, len(places)):
                pa, pb = [photos[i] for i in places[a]], [photos[i] for i in places[b]]
                if touching(pa, pb, rank=rank) and compatible(places[a], places[b]):
                    places[a] = sorted(places[a] + places[b])
                    del places[b]
                    changed = True
                    break
            if changed:
                break
    return sorted(places, key=lambda g: (-len(g), g[0]))


# --- 6. Report -----------------------------------------------------------------------


def contact_sheet(members, out: Path, title: str, path: Path, thumb: int = 240, cols: int = 6):
    """Grid of the group's masked photos with their document and page."""
    from PIL import Image, ImageDraw

    rows = (len(members) + cols - 1) // cols
    head, label = 34, 18
    sheet = Image.new("RGB", (cols * thumb, head + rows * (thumb + label)), "white")
    d = ImageDraw.Draw(sheet)
    d.text((8, 10), title, fill="black")
    for k, p in enumerate(members):
        with Image.open(out / p["file"]) as im:
            im = im.convert("RGB")
            im.thumbnail((thumb - 6, thumb - 6))
        x, y = (k % cols) * thumb, head + (k // cols) * (thumb + label)
        sheet.paste(im, (x + (thumb - im.width) // 2, y + (thumb - im.height) // 2))
        src = p["sources"][0]
        where = f"{Path(src['doc']).stem[:22]} p{src['page']}" if src["page"] else Path(src["doc"]).stem[:28]
        if len(p["sources"]) > 1:
            where += f" +{len(p['sources']) - 1}"
        d.text((x + 4, y + thumb + 2), where, fill="black")
    sheet.save(path, quality=88)


def where_text(members) -> str:
    by_doc: dict[str, list] = {}
    for p in members:
        for s in p["sources"]:
            by_doc.setdefault(s["doc"], []).append(s["page"])
    parts = []
    for doc, pages in by_doc.items():
        pages = sorted(x for x in pages if x)
        parts.append(f"{doc} p{pages[0]}-{pages[-1]}" if len(pages) > 1 else f"{doc} p{pages[0]}" if pages else doc)
    return "; ".join(parts)


def clue_text(c: TextClues, n: int = 4) -> str:
    bits = [k.title() for k, _ in c.places.most_common(n)] + [k for k, _ in c.countries.most_common(2)]
    if c.addresses:
        bits.append(f"{round(c.addresses)} address(es), not shown")
    return ", ".join(bits) or "none"


def trip_text(loc: dict | None) -> str:
    """The report's "Known trips" cell."""
    t = (loc or {}).get("trips")
    if not t:
        return "-"
    e = t["support"]
    if e is None:
        return "no record nearby"
    kind = "date matches" if e["date_match"] else f"{e['stays']} stays" if e["stays"] else "known place"
    if (s := e.get("season")) and not e["date_match"]:
        kind += f", {s['stays_fitting']} fit the season: {s['looks']}"
    return f"{e['place']} ({kind})" + (f". Was {t['without']}" if t["moved"] else "")


def write_report(m, groups, out: Path, method: str):
    trips = any("trips" in g.get("location", {}) for g in groups)
    lines = [
        "# Where were these photos taken?",
        "",
        f"{len(m['photos'])} photos from {len(m['docs'])} documents, in {len(groups)} groups of the same place. "
        f"Method: `{method}` + document text. Every person is masked with solid grey; "
        f"{sum(p['people'] for p in m['photos'])} people were masked in "
        f"{sum(p['people'] > 0 for p in m['photos'])} photos. Guesses are city level (0.1 degree).",
        "",
        "| Group | Photos | Where in the documents | Guess | Confidence | Views that agree | Text clues | Next to |" + (" Known trips |" if trips else ""),
        "|---|---|---|---|---|---|---|---|" + ("---|" if trips else ""),
    ]
    for g in groups:
        loc = g.get("location")
        guess = f"{loc['place']} ({loc['lat']}, {loc['lon']})" if loc else "not located"
        conf = f"{loc['label']} ({loc['confidence']:.0%})" if loc else "-"
        fit = f"{round(loc['views_fitting'] * g['views'])} of {g['views']}" if loc else "-"
        lines.append(f"| [{g['id']}](contact_sheets/{g['id']}.jpg) | {len(g['photos'])} | {g['where']} | {guess} | "
                     f"{conf} | {fit} | {g['clues']} | {', '.join(g['next_to'][:3])} |"
                     + (f" {trip_text(loc)} |" if trips else ""))
    lines += [
        "",
        "Confidence: the estimated chance that the guess is within 25 km, from how much of the combined evidence "
        "lies there and how much of the photos is masked (calibrated on public photos). A view is a set of near-identical "
        "photos (counted once). High needs two views, or a view and the text, to agree; a single photo is always low. A group's text clues come from inside its photos, its pages, pages nearby, and (at lower weight) "
        "the rest of its documents. Street addresses are only counted. 'Next to' lists groups on neighbouring "
        "pages: a group with a weak guess (an indoor floor, a close-up) was often taken at the same place as its "
        "neighbour.",
    ]
    if trips:
        lines += ["", "Known trips: whether the supplied travel records or known places support the guess. They only "
                  "choose between places the photos and text already suggest, and the confidence doesn't count them. "
                  "'Was ...' means the photos alone pointed somewhere else."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- Pipeline ------------------------------------------------------------------------


def run(inputs, out, method: str = "auto", settings: CollectionSettings = CollectionSettings(),
        ocr: str = "auto", photo_text: str = "none", sheets: bool = True, log=print,
        fill: str | None = None, trips=None, season: bool = True) -> list[dict]:
    """trips: CSV files of known trips and places (trips.py), or None. season: with trips, also
    compare the season in the outdoor photos with the dates of the stays (season.py)."""
    from .mask_fill import DEFAULT_FILL
    from .masking import PersonMasker

    fill = fill or DEFAULT_FILL
    prior = None
    if trips:
        from .trips import TripPrior, load_visits

        prior = TripPrior(load_visits(trips))  # before the slow steps, so a bad file fails at once
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = find_inputs(inputs)
    if not files:
        raise ValueError("no PDFs or images found")
    log(f"1-3. Extracting and masking photos, reading text ({len(files)} files)...")
    ocr_reader = None
    if ocr != "off":
        try:
            from .photo_text import TesseractReader

            ocr_reader = TesseractReader()
        except Exception as e:  # pytesseract or tesseract missing
            if ocr == "on":
                raise
            log(f"   (no OCR for scanned pages: {e})")
    from .photo_text import make_reader

    needs = any(f.name not in set(json.loads((out / "manifest.json").read_text(encoding="utf-8"))["docs"])
                for f in files) if (out / "manifest.json").exists() else True
    masker = PersonMasker() if needs else None
    reader = make_reader(photo_text) if needs else None
    m = extract(files, out, masker, settings, ocr_reader, reader, log)
    photos = m["photos"]
    log(f"   {len(photos)} photos ({m['skipped']} blank skipped)")

    log("4. Grouping photos of the same place...")
    vecs = embed_photos(m, out, fill=fill)
    idx_groups = group(vecs, photos, settings)

    evidence = photo_evidence(m, out, method, log, fill) if method != "none" else {}
    n_scenes = len(idx_groups)
    scene_of = {i: k for k, idx in enumerate(idx_groups) for i in idx}
    if evidence:
        idx_groups = merge_scenes(idx_groups, photos, evidence, settings)
    log(f"   {n_scenes} visual scenes -> {len(idx_groups)} places")
    reader = features = None
    if prior and season and evidence:
        from .season import SeasonReader

        reader, features = SeasonReader(), photo_features(m, out)
    log("5-6. Locating groups and writing the report...")
    groups = []
    (out / "contact_sheets").mkdir(exist_ok=True)
    for k, idx in enumerate(idx_groups, 1):
        members = [photos[i] for i in idx]
        clues = group_text(m, members, settings)
        g = {"id": f"group_{k:02d}", "photos": [p["id"] for p in members], "where": where_text(members),
             "clues": clue_text(clues), "text_clues": {**clues.to_json(), "places": dict(clues.places.most_common(10))}}
        g["text_clues"].pop("dates", None)
        g["dates"] = [d for d, _ in clues.dates.most_common(5)]
        if evidence:
            by_scene: dict[int, list] = {}
            for i in idx:
                by_scene.setdefault(scene_of[i], []).append(photos[i])
            g["views"] = len(by_scene)
            g["location"] = locate_group(list(by_scene.values()), evidence, clues, FuseSettings(), prior,
                                          group_dates(m, members, settings) if prior else (),
                                          reader.read([features[p["id"]] for p in members]) if reader else None)
        groups.append(g)
        if sheets:
            loc = g.get("location")
            title = f"{g['id']}: {len(members)} photos | " + (
                f"{loc['place']} | {loc['label']} confidence" if loc else "not located")
            contact_sheet(members, out, title, out / "contact_sheets" / f"{g['id']}.jpg")
    rank = photo_page_rank(photos) if settings.photo_page_gap else None
    for g, idx in zip(groups, idx_groups):
        g["next_to"] = [h["id"] for h, jdx in zip(groups, idx_groups)
                        if h is not g and touching([photos[i] for i in idx], [photos[j] for j in jdx], rank=rank)]
    (out / "groups.json").write_text(json.dumps(groups, indent=1, ensure_ascii=False), encoding="utf-8")
    write_report(m, groups, out, method)
    log(f"Done: {out / 'report.md'}")
    return groups


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Group the photos in a collection of documents by place and guess each place's city. "
        "Every person in every photo is masked before anything is saved.")
    ap.add_argument("inputs", nargs="+", help="PDF files, images, or folders of them")
    ap.add_argument("-o", "--out", required=True, help="output folder (also the cache; re-runs resume)")
    ap.add_argument("--method", default="auto", choices=["auto", "mp16", "none"],
                    help="model for each photo's candidates; none = only extract, mask and group")
    ap.add_argument("--group-threshold", type=float, default=CollectionSettings.group_threshold,
                    help="similarity needed to join a group (higher = smaller, purer groups)")
    ap.add_argument("--ocr", default="auto", choices=["auto", "on", "off"],
                    help="OCR scanned pages without a text layer (needs tesseract)")
    ap.add_argument("--photo-text", default="none", choices=["none", "tesseract", "vlm"],
                    help="also read text inside photos (labels, signs); vlm is slow but reads small text")
    from .mask_fill import DEFAULT_FILL, FILLS

    ap.add_argument("--fill", choices=FILLS, default=DEFAULT_FILL,
                    help="how the grey person masks are shown to the models (only for embedding; the saved photos "
                         "stay masked with grey); grey = as saved. See results/mask_fill")
    ap.add_argument("--trips", nargs="+", metavar="CSV",
                    help="known trips and places (place,lat,lon,start,end,source; see geolocate-trips): a gentle nudge "
                         "between the places the photos already suggest")
    ap.add_argument("--no-season", action="store_true", help="with --trips: don't compare the season in the photos "
                    "with the dates of the trips")
    args = ap.parse_args(argv)
    s = CollectionSettings(group_threshold=args.group_threshold)
    run(args.inputs, args.out, args.method, s, args.ocr, args.photo_text, fill=args.fill, trips=args.trips,
        season=not args.no_season)


if __name__ == "__main__":
    main()
