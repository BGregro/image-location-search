"""Recognise places we already have reference photos of ("known places").

Guessing a location from scratch needs outdoor clues, so it is weak indoors. But
a room that also appears in a published photo can simply be recognised.

`geolocate-known build -o lib/` makes the library from public reference photos
listed in known_places.json (or --sources your.json). `geolocate-known match
out/ --library lib/` compares every photo of a geolocate-collection or
geolocate-bulk output with it and adds the result to that output's report.

Two checks, because one is not enough:

1. **Looks alike.** MegaLoc similarity (the vectors the collection run already
   cached) shortlists the most similar references.
2. **Same details in the same arrangement.** Local details (SIFT keypoints) of
   the photo and each shortlisted reference are matched, and the matches must
   fit one camera movement (a RANSAC geometry check). Two different white
   bedrooms look alike, but their details don't line up.

Only photos passing the second check are "recognised". Passing only the first is
"looks alike": a lead to check by eye.

The project's rules apply to reference photos too: they are downloaded into
memory (bulk.fetch), every person is masked before anything is computed, and
**no reference image is kept**, not even masked. The library holds vectors,
keypoint descriptors, and each photo's source link, author and licence. Nothing
is computed from faces. Only use it for publicly documented properties; the
place entries are city level.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .collection import CollectionSettings, fingerprint, open_pdf, pdf_images
from .masking import GREY

PLACES_FILE = Path(__file__).with_name("known_places.json")
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
COMMONS_WIDTHS = (960, 500, 330)  # Wikimedia asks tools for thumbnails in standard widths, not originals
IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp"}


@dataclass(frozen=True)
class KnownSettings:
    work_size: int = 1024  # long side of the copy the keypoints are read from
    keypoints: int = 1500
    ratio: float = 0.8  # Lowe's ratio test
    shortlist: int = 10  # references per photo that get the detail check
    min_inliers: int = 20  # matched details that fit one camera movement -> "recognised"
    min_similarity: float = 0.2  # and the photos must look somewhat alike overall: one shared painting isn't a room
    look_alike: float = 0.3  # MegaLoc similarity for "looks alike" (wrong places scored up to 0.16, results/known_places)
    max_masked: float = 0.6  # references with more than this masked say nothing about the place


# --- Local details -----------------------------------------------------------------------


def grey_area(rgb: np.ndarray, margin: int = 6) -> np.ndarray:
    """Pixels in or next to a person mask. The outline of a mask is not a detail of the place."""
    import cv2

    near = (np.abs(rgb.astype(np.int16) - np.array(GREY)) <= 4).all(-1).astype(np.uint8)
    # opening: only solid areas count, not the odd grey pixel of a wall
    solid = cv2.morphologyEx(near, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    return cv2.dilate(solid, np.ones((2 * margin + 1,) * 2, np.uint8)).astype(bool)


def local_details(image, s: KnownSettings = KnownSettings()) -> tuple[np.ndarray, np.ndarray]:
    """(points (n, 2) float32, descriptors (n, 128) uint8) of an already masked photo."""
    import cv2

    im = image.convert("RGB")
    im.thumbnail((s.work_size, s.work_size))
    rgb = np.asarray(im)
    allowed = (~grey_area(rgb)).astype(np.uint8) * 255
    kps, desc = cv2.SIFT_create(nfeatures=s.keypoints).detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), allowed)
    if desc is None or not len(kps):  # e.g. an almost blank photo; OpenCV gives either
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    return np.array([k.pt for k in kps], np.float32), desc.astype(np.uint8)


def matching_details(a, b, s: KnownSettings = KnownSettings()) -> int:
    """How many details of two photos match and fit one camera movement."""
    import cv2

    (pa, da), (pb, db) = a, b
    if min(len(pa), len(pb)) < 8:
        return 0

    def root(d):  # RootSIFT: compares better than plain SIFT
        d = d.astype(np.float32)
        return np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9))

    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(root(da), root(db), k=2)
    good = sorted((p[0] for p in pairs if len(p) == 2 and p[0].distance < s.ratio * p[1].distance),
                  key=lambda m: m.distance)
    # each reference detail once: repeated texture otherwise piles up on one point
    used, one = set(), []
    for m in good:
        if m.trainIdx not in used:
            used.add(m.trainIdx)
            one.append(m)
    if len(one) < 8:
        return 0
    x, y = np.float32([pa[m.queryIdx] for m in one]), np.float32([pb[m.trainIdx] for m in one])
    cv2.setRNGSeed(0)
    _, inl = cv2.findFundamentalMat(x, y, cv2.USAC_MAGSAC, 2.0, 0.999, 10000)
    if inl is None:
        return 0
    keep = inl.ravel().astype(bool)
    # count spots, not points: a cluster on one object is weak evidence for a whole room
    return len({tuple(p) for p in np.round(x[keep] / 8).astype(int)})


# --- The library -------------------------------------------------------------------------


class Library:
    def __init__(self, places: dict, refs: list[dict], vecs: np.ndarray, details: list[tuple], done=()):
        self.places, self.refs, self.vecs, self.details = places, refs, vecs, details
        self.done = list(done)  # files already handled, so an interrupted build can go on

    def save(self, path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        counts = np.array([len(p) for p, _ in self.details], np.int64)
        # both files are replaced only once fully written, so an interruption can't spoil the library
        np.savez_compressed(
            path / "library.new.npz", vecs=self.vecs.astype(np.float16), counts=counts,
            points=np.concatenate([p for p, _ in self.details]) if self.details else np.zeros((0, 2), np.float32),
            descriptors=np.concatenate([d for _, d in self.details]) if self.details else np.zeros((0, 128), np.uint8))
        (path / "references.new.json").write_text(json.dumps(
            {"places": self.places, "references": self.refs, "done": self.done}, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(path / "library.new.npz", path / "library.npz")
        os.replace(path / "references.new.json", path / "references.json")

    @classmethod
    def load(cls, path) -> "Library":
        path = Path(path)
        j = json.loads((path / "references.json").read_text(encoding="utf-8"))
        z = np.load(path / "library.npz")
        cuts = np.cumsum(z["counts"])[:-1]
        n = min(len(j["references"]), len(z["counts"]))  # the same, unless stopped between the two files
        details = list(zip(np.split(z["points"], cuts), np.split(z["descriptors"], cuts)))[:n]
        refs = j["references"][:n]
        lost = {r["title"] for r in j["references"][n:]}
        return cls(j["places"], refs, z["vecs"][:n].astype(np.float32), details,
                   [d for d in j.get("done", []) if d.split("/", 1)[1] not in lost])


# --- Reference photos --------------------------------------------------------------------


def patiently(call, tries: int = 12):
    """call(), waiting as long as the site asks when it answers "too many requests"."""
    for k in range(tries):
        try:
            return call()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or k == tries - 1:
                raise
            wait = e.headers.get("Retry-After") or ""
            time.sleep(min(int(wait) + 1 if wait.isdigit() else 5 * 2**k, 120))


def _get_json(url: str) -> dict:
    def call():
        req = urllib.request.Request(url, headers={"User-Agent": "geolocate-known/0.1 (image place recognition)"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)

    return patiently(call)


def _plain(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html or "")).strip()


def thumbnail_url(url: str, width: int) -> str:
    """The largest standard-width thumbnail of a Commons original (the original itself if it is tiny)."""
    url = url.split("?")[0]
    head, sep, path = url.partition("//upload.wikimedia.org/wikipedia/commons/")
    w = next((w for w in COMMONS_WIDTHS if w < width), None)
    if not sep or w is None:
        return url
    return f"{head}//thumb.wikimedia.org/wikipedia/commons/thumb/{path}/{w}px-{path.rsplit('/', 1)[-1]}"


def commons_files(source: dict, get=_get_json) -> list[dict]:
    """Photos of a Wikimedia Commons category (or listed files), with author and licence."""
    base = {"action": "query", "format": "json", "prop": "imageinfo", "iiprop": "url|mime|size|extmetadata",
            "iiextmetadatafilter": "LicenseShortName|Artist"}
    if "commons_category" in source:
        base |= {"generator": "categorymembers", "gcmtype": "file", "gcmlimit": 50,
                 "gcmtitle": "Category:" + source["commons_category"]}
        queries = [base]
    else:
        t = ["File:" + f for f in source["commons_files"]]
        queries = [base | {"titles": "|".join(t[i : i + 15])} for i in range(0, len(t), 15)]  # long titles, short URLs
    skip = set(source.get("exclude", []))
    drop = re.compile(source["exclude_matching"], re.I) if source.get("exclude_matching") else None
    out = []
    for q in queries:
        cont: dict = {}
        while True:
            r = get(COMMONS_API + "?" + urllib.parse.urlencode(q | cont))
            for page in r.get("query", {}).get("pages", {}).values():
                info = (page.get("imageinfo") or [None])[0]
                title = page["title"].removeprefix("File:")
                if info is None or info["mime"] not in IMAGE_MIMES or title in skip \
                        or (drop and drop.search(title)):
                    continue
                meta = info.get("extmetadata", {})
                out.append({"title": title, "url": thumbnail_url(info["url"], info["width"]), "page": info["descriptionurl"],
                            "licence": _plain(meta.get("LicenseShortName", {}).get("value")) or "see source page",
                            "author": _plain(meta.get("Artist", {}).get("value"))[:200] or "see source page"})
            cont = r.get("continue", {})
            if not cont:
                break
    return sorted(out, key=lambda f: f["title"])


def source_items(source: dict, get=_get_json) -> list[dict]:
    """One entry of "sources" -> [{title, url, page, licence, author, pages}]."""
    if "commons_category" in source or "commons_files" in source:
        return commons_files(source, get)
    return [{"title": source.get("title") or source["url"].rsplit("/", 1)[-1], "url": source["url"],
             "page": source.get("page", source["url"]), "licence": source.get("licence", "see source page"),
             "author": source.get("author", "see source page"), "pages": source.get("pages")}]


def doc_images(doc, pages, min_side: int):
    """(page number or None, image) for each photo in an in-memory PDF or image."""
    from PIL import Image, ImageOps

    if doc.suffix == ".pdf":
        pdf = open_pdf(doc)
        try:
            for page in pdf:
                if pages is None or pages[0] <= page.number + 1 <= pages[1]:
                    for im in pdf_images(pdf, page, min_side):
                        yield page.number + 1, im
        finally:
            pdf.close()
    else:
        with Image.open(io.BytesIO(doc.getvalue())) as im:
            yield None, ImageOps.exif_transpose(im).convert("RGB")


def _fetch_all(item, work, headers, log) -> list:
    """The documents behind one link, in memory."""
    from .bulk import BulkSettings, fetch

    def call():
        with closing(fetch(item["url"], work, BulkSettings(), headers, log)) as docs:
            return list(docs)

    return patiently(call)


def build(config: dict, out, work_dir=None, masker=None, embedder=None, s: KnownSettings = KnownSettings(),
          headers: dict | None = None, pause: float = 1.0, get=_get_json, log=print) -> Library:
    """Download, mask, describe, forget. Only vectors, descriptors and source links are written."""
    from .bulk import WorkDir, interrupts_as_keyboard, temp_redirect

    unknown = {src["place"] for src in config["sources"]} - set(config["places"])
    if unknown:
        raise ValueError(f"sources name places that are not listed: {sorted(unknown)}")
    if masker is None:
        from .masking import PersonMasker

        masker = PersonMasker()
    if embedder is None:
        from .megaloc import MegaLocEmbedder

        embedder = MegaLocEmbedder()
    refs, vecs, details, done, failed = [], [], [], [], 0
    if (Path(out) / "references.json").exists():
        old = Library.load(out)
        refs, vecs, details, done = old.refs, list(old.vecs), old.details, old.done
        log(f"Continuing the library in {out}: {len(refs)} photos so far")
    seen = {r["fingerprint"]: r["place"] for r in refs}

    def save():
        lib = Library(config["places"], refs, np.stack(vecs), details, done)
        lib.save(out)
        return lib

    c = CollectionSettings()
    work = WorkDir(work_dir, log)
    try:
        with interrupts_as_keyboard():
            work.open()
            with temp_redirect(work):
                for source in config["sources"]:
                    items = source_items(source, get)
                    log(f"{source['place']}: {len(items)} file(s) from "
                        f"{source.get('commons_category') or source.get('url') or 'Wikimedia Commons'}")
                    for k, item in enumerate(items, 1):
                        key = f"{source['place']}/{item['title']}"
                        if key in done:
                            continue
                        try:
                            for doc in _fetch_all(item, work, headers, log):
                                for page_no, im in doc_images(doc, item.get("pages"), c.min_side):
                                    if min(im.size) < c.min_side or np.asarray(im.convert("L"), np.float32).std() < c.min_std:
                                        continue
                                    fp = fingerprint(im)
                                    if fp in seen:
                                        if seen[fp] != source["place"]:
                                            log(f"    skipped {item['title']}: already listed for {seen[fp]}")
                                        continue
                                    r = masker.mask(im)
                                    if r.masked_fraction > s.max_masked:
                                        log(f"    skipped {item['title']}: mostly people")
                                        continue
                                    seen[fp] = source["place"]
                                    refs.append({"id": f"ref_{len(refs) + 1:04d}", "place": source["place"],
                                                 "title": item["title"], "pdf_page": page_no, "page": item["page"],
                                                 "author": item["author"], "licence": item["licence"],
                                                 "masked_fraction": round(r.masked_fraction, 4), "fingerprint": fp})
                                    vecs.append(np.asarray(embedder.embed([r.image]), np.float32)[0])
                                    details.append(local_details(r.image, s))
                                doc.close()
                            done.append(key)
                        except (OSError, urllib.error.URLError) as e:  # one dead link shouldn't lose the rest
                            failed += 1
                            log(f"    failed: {item['title']}: {type(e).__name__}: {e}")
                        work.empty()
                        if k % 25 == 0 and refs:
                            save()
                            log(f"    {k} of {len(items)}")
                        time.sleep(pause)  # be polite to the host
                work.verify_empty()
    finally:
        work.close()
        log(f"Temp folder removed: {'yes, verified' if work.verified_gone else 'NO, check ' + str(work.path)}")
    if not refs:
        raise ValueError("no reference photos could be read")
    lib = save()
    for pid in config["places"]:
        log(f"  {pid}: {sum(r['place'] == pid for r in refs)} reference photos")
    retry = " (run again to retry them)" if failed else ""
    log(f"Library: {len(refs)} photos described, {failed} failed{retry}. No images kept.")
    return lib


# --- Matching ----------------------------------------------------------------------------


def match_photo(vec: np.ndarray, details, lib: Library, s: KnownSettings = KnownSettings(), skip=()) -> list[dict]:
    """Best reference per place, strongest first. `details` may be a function (only called when needed)."""
    sims = lib.vecs @ vec
    order = [int(i) for i in np.argsort(-sims) if int(i) not in skip][: s.shortlist]
    d = details() if callable(details) else details
    best: dict[str, dict] = {}
    for i in order:
        n = matching_details(d, lib.details[i], s)
        hit = {"place": lib.refs[i]["place"], "reference": lib.refs[i]["id"], "similarity": round(float(sims[i]), 3),
               "matching_details": n, "recognised": n >= s.min_inliers and bool(sims[i] >= s.min_similarity)}
        old = best.get(hit["place"])
        if old is None or (n, hit["similarity"]) > (old["matching_details"], old["similarity"]):
            best[hit["place"]] = hit
    return sorted(best.values(), key=lambda h: (-h["recognised"], -h["matching_details"], -h["similarity"]))


def group_verdict(hits: dict[str, list[dict]], s: KnownSettings = KnownSettings()) -> dict | None:
    """hits: photo id -> match_photo(). One verdict for photos of the same place."""
    recognised: dict[str, dict] = {}
    for pid, hs in hits.items():
        for h in hs:
            if h["recognised"]:
                recognised.setdefault(h["place"], {})[pid] = h
    if len(recognised) > 1:
        return {"verdict": "conflict", "places": sorted(recognised)}
    if recognised:
        (place, by_photo), = recognised.items()
        return {"verdict": "recognised", "place": place, "photos": by_photo}
    alike = {pid: max(hs, key=lambda h: h["similarity"]) for pid, hs in hits.items() if hs}
    alike = {pid: h for pid, h in alike.items() if h["similarity"] >= s.look_alike}
    if alike and len({h["place"] for h in alike.values()}) == 1:
        return {"verdict": "looks alike", "place": next(iter(alike.values()))["place"], "photos": alike}
    return None


SECTION = "## Known places"


def match_collection(out, library, s: KnownSettings = KnownSettings(), embedder=None, log=print) -> list[dict]:
    """Add "known_place" to groups in out/groups.json and a section to report.md."""
    from PIL import Image

    from .collection import embed_photos

    out = Path(out)
    lib = library if isinstance(library, Library) else Library.load(library)
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    groups = json.loads((out / "groups.json").read_text(encoding="utf-8"))
    vecs = dict(zip([p["id"] for p in m["photos"]], embed_photos(m, out, embedder)))
    files = {p["id"]: p["file"] for p in m["photos"]}
    refs = {r["id"]: r for r in lib.refs}

    def details(pid):
        with Image.open(out / files[pid]) as im:
            return local_details(im, s)

    found = []
    for g in groups:
        g.pop("known_place", None)
        v = group_verdict({pid: match_photo(vecs[pid], lambda pid=pid: details(pid), lib, s) for pid in g["photos"]}, s)
        if v:
            g["known_place"] = v
            found.append(g)
    (out / "groups.json").write_text(json.dumps(groups, indent=1, ensure_ascii=False), encoding="utf-8")

    lines = ["", SECTION, ""]
    if found:
        lines += ["| Group | Result | Place | Photos | Closest reference photo |", "|---|---|---|---|---|"]
        for g in found:
            v = g["known_place"]
            if v["verdict"] == "conflict":
                names = " / ".join(lib.places[p]["name"] for p in v["places"])
                lines.append(f"| {g['id']} | conflict, check by eye | {names} | - | - |")
                continue
            p = lib.places[v["place"]]
            best = max(v["photos"].values(), key=lambda h: (h["matching_details"], h["similarity"]))
            r = refs[best["reference"]]
            lines.append(f"| {g['id']} | **{v['verdict']}** | {p['name']}, {p['city']} | {len(v['photos'])} of "
                         f"{len(g['photos'])} | [{r['title'].replace('|', ' ')}]({r['page']}) "
                         f"({best['matching_details']} matching details, similarity {best['similarity']}) |")
    else:
        lines.append("No group matches a reference photo.")
    lines += ["", "Recognised: details of the photo line up with a public reference photo of that place. Looks alike: "
              "only the overall look is similar, so treat it as a lead and compare by eye. No match does not mean "
              "the photo is from somewhere else: most rooms have no reference photo. Furniture and art can move "
              "between houses, so a match on one object alone is weaker than a match on the room."]
    report = out / "report.md"
    text = report.read_text(encoding="utf-8").split("\n" + SECTION)[0].rstrip("\n") + "\n"
    report.write_text(text + "\n".join(lines) + "\n", encoding="utf-8")
    n = {k: sum(g["known_place"]["verdict"] == k for g in found) for k in ("recognised", "looks alike", "conflict")}
    log(f"Known places: {n['recognised']} of {len(groups)} groups recognised, {n['looks alike']} look alike, "
        f"{n['conflict']} in conflict")
    return found


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Recognise places that have public reference photos.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="download reference photos into memory and keep only their description")
    b.add_argument("-o", "--out", required=True, help="library folder")
    b.add_argument("--sources", default=str(PLACES_FILE), help="JSON file with places and photo sources")
    b.add_argument("--work-dir", help="temp folder for big downloads; must not be in OneDrive or another synced folder")
    b.add_argument("--header", action="append", default=[], metavar="'Name: value'", help="extra HTTP header (repeatable)")
    k = sub.add_parser("match", help="compare a geolocate-collection/-bulk output with the library")
    k.add_argument("out", help="output folder of geolocate-collection or geolocate-bulk")
    k.add_argument("--library", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        headers = {n.strip(): v.strip() for n, v in (h.split(":", 1) for h in args.header)}
        build(json.loads(Path(args.sources).read_text(encoding="utf-8")), args.out, args.work_dir, headers=headers)
    else:
        match_collection(args.out, args.library)


if __name__ == "__main__":
    main()
