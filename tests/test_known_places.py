"""geolocate-known: recognises a place from reference photos, keeps no images."""

import json

import numpy as np
import pytest
from PIL import Image

from geolocate.known_places import PLACES_FILE, KnownSettings, Library, commons_files, group_verdict, thumbnail_url

QUIET = lambda *a, **k: None


def scene(seed: int, size=(640, 480)) -> Image.Image:
    """A made-up 'room' full of distinct shapes."""
    from PIL import ImageDraw

    rng = np.random.default_rng(seed)
    im = Image.new("RGB", size, tuple(int(x) for x in rng.integers(60, 200, 3)))
    d = ImageDraw.Draw(im)
    for _ in range(160):
        x, y = rng.integers(0, size[0]), rng.integers(0, size[1])
        w, h = rng.integers(8, 60, 2)
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        (d.rectangle if rng.random() < 0.5 else d.ellipse)((x, y, x + w, y + h), fill=c)
    return im


def moved(im):
    """The same scene from another position."""
    w, h = im.size
    return im.transform((w, h), Image.PERSPECTIVE, (0.9, 0.05, 20, 0.02, 0.92, 10, 0.0001, 0.00005), Image.BICUBIC)


class NoPeople:
    def mask(self, image):
        from geolocate.masking import MaskResult

        return MaskResult(image.convert("RGB"), 0, 0.0)


class ColourEmbedder:
    def embed(self, images):
        v = np.stack([np.asarray(im.convert("RGB").resize((8, 6)), np.float32).ravel() for im in images])
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def hit(place, recognised=False, similarity=0.6):
    return {"place": place, "reference": "ref_0001", "similarity": similarity,
            "matching_details": 50 if recognised else 3, "recognised": recognised}


def test_places_file_is_city_level_and_sources_name_listed_places():
    c = json.loads(PLACES_FILE.read_text(encoding="utf-8"))
    for p in c["places"].values():
        assert round(p["lat"], 1) == p["lat"] and round(p["lon"], 1) == p["lon"]
    assert {s["place"] for s in c["sources"]} <= set(c["places"])


def test_details_line_up_only_for_the_same_scene():
    pytest.importorskip("cv2")
    from geolocate.known_places import local_details, matching_details

    a, b, other = (local_details(x) for x in (scene(1), moved(scene(1)), scene(2)))
    assert matching_details(a, b) >= KnownSettings().min_inliers
    assert matching_details(a, other) < KnownSettings().min_inliers


def test_person_mask_outline_is_not_a_detail():
    pytest.importorskip("cv2")
    from geolocate.known_places import local_details
    from geolocate.masking import GREY

    im = scene(3)
    im.paste(GREY, (200, 100, 400, 400))
    pts, _ = local_details(im)
    inside = (pts[:, 0] > 197) & (pts[:, 0] < 403) & (pts[:, 1] > 97) & (pts[:, 1] < 403)
    assert len(pts) and not inside.any()


def test_photo_without_details_can_be_saved(tmp_path):
    pytest.importorskip("cv2")
    from geolocate.known_places import Library, local_details

    details = [local_details(x) for x in (scene(1), Image.new("RGB", (400, 400), (200, 200, 200)))]
    assert details[1][0].shape == (0, 2) and details[1][1].shape == (0, 128)
    refs = [{"id": f"ref_{i}", "title": f"{i}.jpg", "place": "x"} for i in (1, 2)]
    Library({"x": {}}, refs, np.eye(2, 4, dtype=np.float32), details).save(tmp_path)
    assert [len(p) for p, _ in Library.load(tmp_path).details] == [len(details[0][0]), 0]


def test_group_verdicts():
    assert group_verdict({"1": [hit("a", True)], "2": [hit("b")]})["place"] == "a"
    assert group_verdict({"1": [hit("a", True)], "2": [hit("b", True)]})["verdict"] == "conflict"
    assert group_verdict({"1": [hit("a")]})["verdict"] == "looks alike"
    assert group_verdict({"1": [hit("a")], "2": [hit("b")]}) is None  # leads disagree: no claim
    assert group_verdict({"1": [hit("a", similarity=0.2)]}) is None


def test_library_round_trip(tmp_path):
    d = [(np.ones((n, 2), np.float32) * n, np.full((n, 128), n, np.uint8)) for n in (3, 0, 5)]
    Library({"a": {}}, [{"id": str(i)} for i in range(3)], np.eye(3, dtype=np.float32), d).save(tmp_path)
    lib = Library.load(tmp_path)
    assert [len(p) for p, _ in lib.details] == [3, 0, 5]
    assert (lib.details[2][1] == 5).all() and (lib.vecs == np.eye(3)).all()


def test_commons_files_follows_pages_and_skips_videos_and_excluded():
    def page(title, mime="image/jpeg"):
        return {"title": "File:" + title, "imageinfo": [{"mime": mime, "url": "u", "width": 1152, "descriptionurl": "p",
                "extmetadata": {"LicenseShortName": {"value": "CC BY 2.0"}, "Artist": {"value": "<a href='x'>Ann</a>"}}}]}

    replies = [{"query": {"pages": {"1": page("b.jpg"), "2": page("v.webm", "video/webm")}}, "continue": {"gcmcontinue": "x"}},
               {"query": {"pages": {"3": page("a.jpg"), "4": page("person.jpg")}}}]
    urls = []

    def get(url):
        urls.append(url)
        return replies[len(urls) - 1]

    files = commons_files({"commons_category": "X", "exclude": ["person.jpg"]}, get)
    assert [f["title"] for f in files] == ["a.jpg", "b.jpg"]
    assert files[0]["author"] == "Ann" and files[0]["licence"] == "CC BY 2.0"
    assert "gcmcontinue=x" in urls[1]


def test_thumbnail_is_a_standard_width_below_the_original():
    u = "https://upload.wikimedia.org/wikipedia/commons/0/05/A_b.jpg"
    t = "https://thumb.wikimedia.org/wikipedia/commons/thumb/0/05/A_b.jpg/"
    assert thumbnail_url(u + "?utm=1", 1152) == t + "960px-A_b.jpg"
    assert thumbnail_url(u, 769) == t + "500px-A_b.jpg"
    assert thumbnail_url(u, 200) == u


def test_interrupted_build_goes_on_where_it_stopped(tmp_path):
    pytest.importorskip("cv2")
    from geolocate.known_places import build

    for n in (1, 2):
        scene(n).save(tmp_path / f"room{n}.png")
    src = [{"place": "a", "url": (tmp_path / f"room{n}.png").as_uri()} for n in (1, 2)]

    class Counting(NoPeople):
        calls = 0

        def mask(self, image):
            Counting.calls += 1
            return super().mask(image)

    for sources in (src[:1], src, src):
        build({"places": {"a": {}}, "sources": sources}, tmp_path / "lib", tmp_path / "work", Counting(),
              ColourEmbedder(), pause=0, log=QUIET)
    lib = Library.load(tmp_path / "lib")
    assert len(lib.refs) == len(lib.vecs) == len(lib.details) == 2 and Counting.calls == 2


def test_build_keeps_no_images_and_match_recognises_the_room(tmp_path):
    pytest.importorskip("cv2")
    from geolocate.known_places import build, match_collection

    remote = tmp_path / "remote"
    remote.mkdir()
    for n in (1, 2):
        scene(n).save(remote / f"room{n}.png")
    config = {"places": {p: {"name": p, "city": "Testville"} for p in ("a", "b")},
              "sources": [{"place": p, "url": (remote / f"room{n}.png").as_uri()} for p, n in (("a", 1), ("b", 2))]}
    lib = tmp_path / "lib"
    work = tmp_path / "work"
    build(config, lib, work, NoPeople(), ColourEmbedder(), pause=0, log=QUIET)
    assert sorted(f.name for f in lib.rglob("*")) == ["library.npz", "references.json"]
    assert not work.exists()

    out = tmp_path / "out"
    (out / "photos").mkdir(parents=True)
    moved(scene(1)).save(out / "photos/1.jpg", quality=90)
    scene(9).save(out / "photos/2.jpg", quality=90)
    photos = [{"id": i, "file": f"photos/{i}.jpg"} for i in "12"]
    (out / "manifest.json").write_text(json.dumps({"photos": photos}))
    (out / "groups.json").write_text(json.dumps([{"id": f"g{i}", "photos": [i]} for i in "12"]))
    (out / "report.md").write_text("# Report\n")
    for _ in range(2):  # running it again replaces the section instead of repeating it
        match_collection(out, lib, embedder=ColourEmbedder(), log=QUIET)
    g1, g2 = json.loads((out / "groups.json").read_text())
    assert g1["known_place"]["verdict"] == "recognised" and g1["known_place"]["place"] == "a"
    assert g2.get("known_place", {}).get("verdict") != "recognised"
    assert (out / "report.md").read_text().count("## Known places") == 1
