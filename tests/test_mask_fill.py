import numpy as np
import pytest
from PIL import Image

from geolocate.mask_fill import (FILLS, fill_batch, fill_views, grey_mask, largest_empty_rect, person_free_crops)
from geolocate.masking import GREY, apply_mask


def noisy_photo(h=120, w=160, seed=0):
    rng = np.random.default_rng(seed)
    base = np.linspace(40, 220, w)[None, :, None] + rng.normal(0, 12, (h, w, 3))
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def person(h=120, w=160, box=(40, 60, 100, 95)):
    m = np.zeros((h, w), bool)
    t, l, b, r = box
    m[t:b, l:r] = True
    return m


def test_grey_mask_finds_the_fill_and_only_it():
    m = person()
    masked = apply_mask(noisy_photo(), m)
    found = grey_mask(masked)
    iou = (found & m).sum() / (found | m).sum()
    assert iou > 0.8 and found[m].mean() > 0.99


def test_grey_mask_ignores_a_grey_wall_with_texture():
    rng = np.random.default_rng(1)
    wall = np.clip(128 + rng.normal(0, 3, (120, 160, 3)), 0, 255).astype(np.uint8)  # grey, but not the flat fill
    assert not grey_mask(Image.fromarray(wall)).any()


def test_largest_empty_rect():
    blocked = np.zeros((10, 12), bool)
    blocked[:, 4] = True  # wall at column 4: right part 10 x 7 is the biggest
    area, t, l, b, r = largest_empty_rect(blocked)
    assert (area, t, l, b, r) == (70, 0, 5, 10, 12)


def test_person_free_crops_avoid_the_mask_and_do_not_overlap():
    m = person()
    crops = person_free_crops(m)
    assert 1 <= len(crops) <= 3
    boxes = [b for b, _ in crops]
    for l, t, r, b in boxes:
        assert not m[t:b, l:r].any()
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, c = boxes[i], boxes[j]
            assert min(a[2], c[2]) <= max(a[0], c[0]) or min(a[3], c[3]) <= max(a[1], c[1])
    assert [s for _, s in crops] == sorted([s for _, s in crops], reverse=True)


@pytest.mark.parametrize("fill", ["mean", "crop", "crops"])
def test_fill_views_leave_no_grey_fill(fill):
    m = person()
    masked = apply_mask(noisy_photo(), m)
    views = fill_views(masked, fill)
    assert abs(sum(w for _, w in views) - 1) < 1e-9
    for v, _ in views:
        a = np.asarray(v, np.int16)
        assert (np.abs(a - np.array(GREY)).max(2) == 0).mean() < 0.01


def test_inpaint_fills_from_the_masked_copy():
    pytest.importorskip("cv2")
    m = person()
    masked = apply_mask(noisy_photo(), m)
    for fill in ("telea", "ns"):
        (v, w), = fill_views(masked, fill)
        a = np.asarray(v, np.int16)
        assert v.size == masked.size and w == 1.0
        assert (np.abs(a[m] - np.array(GREY)).max(1) == 0).mean() < 0.05


def test_photos_without_masks_pass_unchanged():
    photo = noisy_photo()
    for fill in FILLS:
        (v, w), = fill_views(photo, fill)
        assert w == 1.0 and np.array_equal(np.asarray(v), np.asarray(photo))


def test_fill_batch_owner_index():
    masked = apply_mask(noisy_photo(), person())
    views, weights, owner = fill_batch([noisy_photo(), masked], "crops")
    assert owner[0] == 0 and (owner[1:] == 1).all()
    assert abs(weights[owner == 1].sum() - 1) < 1e-9


def test_unknown_fill():
    with pytest.raises(ValueError):
        fill_views(noisy_photo(), "blur")


def test_same_place_evidence_joins_a_photos_views(monkeypatch):
    from geolocate import same_place
    from geolocate.same_place import Evidence, SamePlaceLocator

    loc = SamePlaceLocator.__new__(SamePlaceLocator)  # no models
    loc.fill = "crops"
    seen = []

    def fake(images):
        seen.append(len(images))
        return [Evidence(np.array([[float(k), 0.0]]), np.ones(1), "everyday") for k in range(len(images))]

    loc._evidence = fake
    masked = apply_mask(noisy_photo(), person())
    evs = SamePlaceLocator.evidence(loc, [noisy_photo(), masked])
    assert len(evs) == 2 and seen[0] >= 3
    assert len(evs[0].latlon) == 1
    assert len(evs[1].latlon) == seen[0] - 1 and abs(evs[1].weight.sum() - 1) < 1e-9


def test_lama_fill_only_changes_the_masked_area():
    from geolocate import mask_fill

    class FakeSession:  # stands in for the ONNX model: paints everything red
        def run(self, _, feeds):
            assert feeds["image"].shape == (1, 3, 512, 512) and feeds["mask"].shape == (1, 1, 512, 512)
            y = np.zeros((1, 3, 512, 512), np.float32)
            y[:, 0] = 255.0
            return [y]

    s = mask_fill.FillSettings(lama_repo="fake/repo")
    mask_fill._LAMA[(s.lama_repo, s.lama_file)] = FakeSession()
    try:
        a = np.full((300, 400, 3), 30, np.uint8)
        mask = np.zeros((300, 400), bool)
        mask[100:200, 150:250] = True
        a[mask] = 128
        [(out, w)] = mask_fill.fill_views(Image.fromarray(a), "lama", mask=mask, s=s)
        o = np.asarray(out)
        assert w == 1.0 and out.size == (400, 300)
        assert (o[~mask] == 30).all()
        assert (o[110:190, 160:240, 0] > 200).all()
    finally:
        mask_fill._LAMA.pop((s.lama_repo, s.lama_file), None)
