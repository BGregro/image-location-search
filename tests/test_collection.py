import json

import numpy as np
import pytest
from PIL import Image

from geolocate.collection import (
    CollectionSettings,
    confidence_label,
    extract,
    group,
    merge_scenes,
    pool,
    touching,
)
from geolocate.doc_clues import TextClues, read_clues, text_evidence
from geolocate.masking import GREY, MaskResult, apply_mask, grow_mask
from geolocate.same_place import Evidence

SAO_PAULO, RIO, PARIS = [-23.55, -46.63], [-22.91, -43.17], [48.86, 2.35]


# --- masking -------------------------------------------------------------------------


def test_apply_mask_fills_solid_grey_at_full_size():
    im = Image.new("RGB", (100, 50), (10, 200, 30))
    mask = np.zeros((10, 20), bool)
    mask[:, :10] = True  # left half, at a smaller working size
    out = np.asarray(apply_mask(im, mask))
    assert (out[:, :50] == GREY).all()
    assert (out[:, 50:] == (10, 200, 30)).all()


def test_grow_mask_adds_margin():
    m = np.zeros((9, 9), bool)
    m[4, 4] = True
    assert grow_mask(m, 2).sum() == 25


# --- text clues ----------------------------------------------------------------------


def test_read_clues_places_countries_dates_and_address_count():
    c = read_clues("Photos taken at Rua Venezuela 123, São Paulo, Brazil on 12/03/2005. Pace Mims")
    assert "sao paulo" in c.places
    assert c.countries["BR"] == 1
    assert c.dates
    assert c.addresses == 1
    assert "pace" not in c.places and "mims" not in c.places  # short single words: OCR noise
    assert "Venezuela 123" not in json.dumps(c.to_json())  # the address itself is never kept


def test_text_evidence_prefers_candidates_in_mentioned_country():
    ev = text_evidence(read_clues("Sao Paulo, Brazil"))
    best = ev.latlon[np.argmax(ev.weight)]
    assert abs(best[0] - SAO_PAULO[0]) < 1 and abs(best[1] - SAO_PAULO[1]) < 1


def test_text_clues_round_trip_and_scaling():
    c = read_clues("Paris, France. Lyon.")
    d = TextClues.from_json(c.to_json()).scaled(0.5)
    assert d.places["paris"] == 0.5


# --- grouping ------------------------------------------------------------------------


def photo(pid, doc="a.pdf", page=1):
    return {"id": pid, "sources": [{"doc": doc, "page": page}], "text_clues": TextClues().to_json()}


def test_group_joins_similar_vectors():
    v = np.array([[1, 0, 0], [0.99, 0.14, 0], [0, 1, 0], [0, 0, 1]], float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    photos = [photo(str(i), page=10 * i) for i in range(4)]
    assert group(v, photos, CollectionSettings(group_threshold=0.5)) == [[0, 1], [2], [3]]


def test_touching_needs_same_document_and_near_pages():
    assert touching([photo("1", page=3)], [photo("2", page=5)])
    assert not touching([photo("1", page=3)], [photo("2", page=6)])
    assert not touching([photo("1", "a.pdf", 3)], [photo("2", "b.pdf", 3)])


def ev(*pts):
    return Evidence(np.array(pts, float), np.full(len(pts), 1 / len(pts)), "retrieval")


def test_merge_scenes_joins_compatible_neighbours_only():
    photos = [photo("1", page=1), photo("2", page=2), photo("3", page=3), photo("4", page=20)]
    evidence = {"1": ev(SAO_PAULO), "2": ev(SAO_PAULO, RIO), "3": ev(PARIS), "4": ev(SAO_PAULO)}
    places = merge_scenes([[0], [1], [2], [3]], photos, evidence, CollectionSettings())
    assert [0, 1] in places  # neighbours that agree
    assert [2] in places  # neighbour that doesn't fit
    assert [3] in places  # agrees, but far away in the document


def test_photo_page_gap_skips_pages_without_photos():
    # garden on p39-42, facade on p45-46; p43 holds another place, p44 has no kept photo
    photos = [photo("g", page=42), photo("x", page=43), photo("f", page=45), photo("far", page=60)]
    evidence = {"g": ev(SAO_PAULO), "x": ev(PARIS), "f": ev(SAO_PAULO), "far": ev(SAO_PAULO)}
    plain = merge_scenes([[0], [1], [2], [3]], photos, evidence, CollectionSettings())
    assert [0] in plain and [2] in plain  # 42 -> 45 is 3 pages: too far
    joined = merge_scenes([[0], [1], [2], [3]], photos, evidence, CollectionSettings(photo_page_gap=True))
    assert [0, 2] in joined  # 2 photo pages apart
    assert [3] in joined  # next photo page, but 15 plain pages away


def test_pool_counts_near_duplicates_once():
    p = pool([ev(SAO_PAULO), ev(SAO_PAULO), ev(RIO)])
    assert p.weight.sum() == pytest.approx(1)
    assert len(p.latlon) == 3


def test_single_photo_is_never_high_confidence():
    assert confidence_label(0.99, 1.0, n_scenes=1, n_photos=1, has_text=False) == "low"
    assert confidence_label(0.9, 1.0, n_scenes=2, n_photos=5, has_text=False) == "high"
    assert confidence_label(0.9, 1.0, n_scenes=1, n_photos=4, has_text=True) == "high"


# --- extraction: only masked copies are written ---------------------------------------


class FakeMasker:
    def mask(self, image):
        return MaskResult(Image.new("RGB", image.size, GREY), people=1, masked_fraction=1.0)


def test_extract_writes_only_masked_photos_and_links_repeats(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    rng = np.random.default_rng(0)
    pic = Image.fromarray(rng.integers(0, 255, (300, 400, 3), np.uint8))
    pic_path = tmp_path / "pic.png"
    pic.save(pic_path)
    for name in ("one.pdf", "two.pdf"):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(50, 50, 450, 350), filename=str(pic_path))
        page.insert_text((50, 400), "Garden of the house in Sao Paulo, Brazil")
        doc.save(tmp_path / name)
    out = tmp_path / "out"
    m = extract([tmp_path / "one.pdf", tmp_path / "two.pdf"], out, FakeMasker(), CollectionSettings(), log=lambda *a: 0)
    assert len(m["photos"]) == 1  # the same photo in both documents
    assert [s["doc"] for s in m["photos"][0]["sources"]] == ["one.pdf", "two.pdf"]
    saved = np.asarray(Image.open(out / m["photos"][0]["file"]))
    assert np.abs(saved.astype(int) - GREY).max() <= 3  # the masked copy, not the original
    assert "sao paulo" in m["pages"]["one.pdf"]["1"]["places"]


# --- evidence: both methods go through geolocate-place's SamePlaceLocator ------------


@pytest.mark.parametrize("method,cache", [("mp16", "evidence_mp16v2.npz"), ("auto", "evidence_auto.npz")])
def test_photo_evidence_uses_same_place_locator(tmp_path, monkeypatch, method, cache):
    import geolocate.same_place as sp
    from geolocate.collection import photo_evidence

    calls = []

    class FakeLocator:
        def __init__(self, method="auto", **kw):
            calls.append(method)

        def evidence(self, images):
            return [Evidence(np.array([SAO_PAULO]), np.ones(1), "mp16" if method == "mp16" else "streetclip") for _ in images]

    monkeypatch.setattr(sp, "SamePlaceLocator", FakeLocator)
    (tmp_path / "p").mkdir()
    Image.new("RGB", (32, 32)).save(tmp_path / "p" / "a.png")
    m = {"photos": [{"id": "a", "file": "p/a.png"}]}
    evs = photo_evidence(m, tmp_path, method, log=lambda *a: 0)
    assert calls == [method] and np.allclose(evs["a"].latlon, [SAO_PAULO])
    assert (tmp_path / "cache" / cache).exists()
    calls.clear()
    photo_evidence(m, tmp_path, method, log=lambda *a: 0)  # cached: no model call
    assert calls == []


def test_photo_evidence_ignores_old_mp16_cache(tmp_path, monkeypatch):
    import geolocate.same_place as sp
    from geolocate.collection import photo_evidence

    class FakeLocator:
        def __init__(self, method="auto", **kw):
            pass

        def evidence(self, images):
            return [Evidence(np.array([RIO]), np.ones(1), "mp16") for _ in images]

    monkeypatch.setattr(sp, "SamePlaceLocator", FakeLocator)
    (tmp_path / "p").mkdir()
    (tmp_path / "cache").mkdir()
    Image.new("RGB", (32, 32)).save(tmp_path / "p" / "a.png")
    obj = lambda xs: np.array(xs + [None], dtype=object)[:-1]
    np.savez(tmp_path / "cache" / "evidence_mp16.npz", ids=np.array(["a"]), latlon=obj([np.array([PARIS])]),
             weight=obj([np.ones(1)]), kind=np.array(["mp16"]))  # a v1 cache
    evs = photo_evidence({"photos": [{"id": "a", "file": "p/a.png"}]}, tmp_path, "mp16", log=lambda *a: 0)
    assert np.allclose(evs["a"].latlon, [RIO])
