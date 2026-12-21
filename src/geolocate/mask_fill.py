"""Feed a person-masked photo to the geolocator without the grey shapes misleading it.

masking.py fills every person with solid grey. That protects people, but big
grey silhouettes are themselves a "feature" for the embedding models: in the
test collection they pulled a São Paulo garden to Nairobi. This module turns a
**masked copy** into what the models see. It never touches the unmasked photo
and cannot bring back what a person looked like:

- `grey`: the masked copy as it is (the old behaviour).
- `mean`: the grey area filled with the mean colour of the rest of the photo.
- `telea` / `ns`: OpenCV inpainting (Telea, Navier-Stokes) of the grey area.
  It only spreads the surrounding background inwards.
- `lama`: LaMa inpainting (big-lama, Apache-2.0; the ONNX export
  Carve/LaMa-ONNX, ~210 MB, downloaded on first use; needs onnxruntime). It
  draws plausible background from the rest of the photo, again from the masked
  copy only.
- `crop`: the largest axis-aligned crop with no grey pixel.
- `crops`: the 2-3 largest non-overlapping such crops, weighted by area. Each
  crop is located separately, then the results are combined.

The filled images are only for embedding: they are never saved or shown.

The grey area is the exact fill colour (masking.GREY), found with a small
tolerance for JPEG noise. The mask saved next to a masked copy can be passed
instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .masking import GREY

FILLS = ("grey", "mean", "telea", "ns", "lama", "crop", "crops")
DEFAULT_FILL = "grey"  # no fill beat grey on 600 masked im2gps3k photos: results/mask_fill/summary.md


@dataclass(frozen=True)
class FillSettings:
    tol: int = 6  # max channel difference from GREY that still counts as grey (JPEG noise)
    min_blob: float = 0.001  # grey areas smaller than this share of the photo are real grey things, not masks
    max_dev: float = 1.2  # mean distance of a grey area's inside from the exact fill colour: the fill sits
    # on it (JPEG adds < 1), a grey wall or sky drifts around it (2-3)
    edge_px: int = 2  # grown around the grey area: JPEG blurs its edge
    min_masked: float = 0.002  # below this masked share the photo is used as it is
    crop_grid: int = 160  # long side of the grid the empty-rectangle search runs on
    min_crop_area: float = 0.10  # a crop must cover at least this share of the photo
    min_crop_side: float = 0.15  # ... and this share of each side
    max_crops: int = 3
    inpaint_radius: int = 5
    inpaint_size: int = 1024  # inpainting runs at most at this long side
    lama_repo: str = "Carve/LaMa-ONNX"
    lama_file: str = "lama_fp32.onnx"  # fixed 512x512 input


DEFAULT = FillSettings()


def grey_mask(image, s: FillSettings = DEFAULT) -> np.ndarray:
    """Boolean (H, W) mask of the grey person fill in a masked copy."""
    from scipy import ndimage

    a = np.asarray(image.convert("RGB"), dtype=np.int16)
    m = (np.abs(a - np.array(GREY, np.int16)).max(2) <= s.tol)
    if not m.any():
        return m
    m = ndimage.binary_opening(m, iterations=2)  # drop scattered grey-ish pixels
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        inner = ndimage.binary_erosion(m, iterations=2)  # away from the JPEG-blurred edge
        dev = np.abs(a - np.array(GREY, np.int16)).mean(2)
        dev = ndimage.mean(dev, lab * inner, range(1, n + 1))
        keep = (sizes >= s.min_blob * m.size) & (np.nan_to_num(dev, nan=99.0) <= s.max_dev)
        m = np.isin(lab, 1 + np.flatnonzero(keep))
        m = ndimage.binary_fill_holes(m)
    if s.edge_px and m.any():
        m = ndimage.binary_dilation(m, iterations=s.edge_px)
    return m


def largest_empty_rect(blocked: np.ndarray) -> tuple[int, int, int, int, int]:
    """Largest axis-aligned rectangle with no blocked cell: (area, top, left, bottom, right), exclusive ends."""
    h, w = blocked.shape
    heights = np.zeros(w, int)
    best = (0, 0, 0, 0, 0)
    for r in range(h):
        heights = np.where(blocked[r], 0, heights + 1)
        stack: list[int] = []  # indices with increasing heights
        for c in range(w + 1):
            cur = heights[c] if c < w else 0
            start = c
            while stack and heights[stack[-1]] >= cur:
                top = stack.pop()
                hgt = heights[top]
                left = stack[-1] + 1 if stack else 0
                area = hgt * (c - left)
                if area > best[0]:
                    best = (area, r - hgt + 1, left, r + 1, c)
                start = left
            if c < w:
                stack.append(c)
    return best


def person_free_crops(mask: np.ndarray, s: FillSettings = DEFAULT) -> list[tuple[tuple[int, int, int, int], float]]:
    """Up to s.max_crops non-overlapping crops without masked pixels: [((left, top, right, bottom), share)]."""
    from PIL import Image

    H, W = mask.shape
    scale = s.crop_grid / max(H, W)
    gh, gw = max(1, round(H * scale)), max(1, round(W * scale))
    # a grid cell is blocked if any pixel in it is masked (MAX filter when shrinking)
    small = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((gw, gh), Image.BOX)) > 0
    blocked, out = small.copy(), []
    for _ in range(s.max_crops):
        area, t, l, b, r = largest_empty_rect(blocked)
        if area == 0:
            break
        if area < s.min_crop_area * gh * gw or (b - t) < s.min_crop_side * gh or (r - l) < s.min_crop_side * gw:
            break
        blocked[t:b, l:r] = True
        box = (int(l * W / gw), int(t * H / gh), int(r * W / gw), int(b * H / gh))
        out.append((box, area / (gh * gw)))
    return out


def inpaint(image, mask: np.ndarray, method: str = "telea", s: FillSettings = DEFAULT):
    import cv2
    from PIL import Image

    im = image.convert("RGB")
    scale = min(1.0, s.inpaint_size / max(im.size))
    small = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS) if scale < 1 else im
    m = Image.fromarray(mask.astype(np.uint8) * 255).resize(small.size, Image.NEAREST)
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    bgr = np.asarray(small)[:, :, ::-1].copy()
    filled = Image.fromarray(cv2.inpaint(bgr, np.asarray(m), s.inpaint_radius, flag)[:, :, ::-1].copy())
    if scale < 1:  # only the masked area comes from the smaller copy
        filled = filled.resize(im.size, Image.LANCZOS)
        out = im.copy()
        out.paste(filled, mask=Image.fromarray(mask.astype(np.uint8) * 255))
        return out
    return filled


_LAMA: dict = {}


def lama_inpaint(image, mask: np.ndarray, s: FillSettings = DEFAULT):
    """LaMa fill of the masked area. The model sees the whole masked copy squeezed
    to 512x512; only the masked area of its output is pasted back at full size."""
    from PIL import Image

    key = (s.lama_repo, s.lama_file)
    if key not in _LAMA:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(s.lama_repo, s.lama_file)
        _LAMA[key] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    sess = _LAMA[key]
    im = image.convert("RGB")
    x = np.asarray(im.resize((512, 512), Image.LANCZOS), np.float32).transpose(2, 0, 1)[None] / 255.0
    m = Image.fromarray(mask.astype(np.uint8) * 255)
    mx = (np.asarray(m.resize((512, 512), Image.BOX), np.float32) > 0).astype(np.float32)[None, None]
    y = sess.run(None, {"image": x, "mask": mx})[0][0].transpose(1, 2, 0)
    filled = Image.fromarray(np.clip(y, 0, 255).round().astype(np.uint8)).resize(im.size, Image.LANCZOS)
    out = im.copy()
    out.paste(filled, mask=m)
    return out


def fill_views(image, fill: str = DEFAULT_FILL, mask: np.ndarray | None = None,
               s: FillSettings = DEFAULT) -> list[tuple[object, float]]:
    """What the models see for one masked copy: [(PIL image, weight)], weights summing to 1.

    Photos without (enough) grey come back unchanged. `crop`/`crops` fall back to
    `telea` inpainting when no crop is big enough (a person fills the photo)."""
    from PIL import Image

    if fill not in FILLS:
        raise ValueError(f"unknown fill {fill!r}; choose from {FILLS}")
    im = image.convert("RGB")
    if fill == "grey":
        return [(im, 1.0)]
    if mask is None:
        mask = grey_mask(im, s)
    else:
        mask = np.asarray(mask, bool)
        if mask.shape != (im.height, im.width):
            mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(im.size, Image.NEAREST)) > 0
    if mask.mean() < s.min_masked:
        return [(im, 1.0)]
    if fill == "mean":
        a = np.asarray(im).copy()
        a[mask] = a[~mask].reshape(-1, 3).mean(0).round().astype(np.uint8)
        return [(Image.fromarray(a), 1.0)]
    if fill in ("telea", "ns"):
        return [(inpaint(im, mask, fill, s), 1.0)]
    if fill == "lama":
        return [(lama_inpaint(im, mask, s), 1.0)]
    crops = person_free_crops(mask, s)
    if not crops:
        return [(inpaint(im, mask, "telea", s), 1.0)]
    if fill == "crop":
        crops = crops[:1]
    total = sum(a for _, a in crops)
    return [(im.crop(box), a / total) for box, a in crops]


def fill_batch(images, fill: str = DEFAULT_FILL, masks=None, s: FillSettings = DEFAULT):
    """Flatten fill_views over a batch: (views, weights, owner index of each view)."""
    views, weights, owner = [], [], []
    for n, im in enumerate(images):
        for v, w in fill_views(im, fill, None if masks is None else masks[n], s):
            views.append(v)
            weights.append(w)
            owner.append(n)
    return views, np.array(weights, float), np.array(owner, int)
