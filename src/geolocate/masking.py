"""Hide every person in a photo before it is saved or shown.

Photo collections (leaked or released documents, archives, court exhibits)
often contain people who never agreed to be published, including victims. A
place can be recognised without them, so the collection tool masks every
person first and only ever writes the masked copy:

1. A COCO instance-segmentation model (Mask2Former, MIT licensed code from
   Meta, weights via Hugging Face) finds every "person" instance. The score
   threshold is low on purpose (0.25): a grey patch over a statue costs a
   little place detail, a missed face costs someone's privacy.
2. Each person's mask is grown by a margin that scales with the person's size
   (hair, hands, blur and shadows at the edge of the mask are covered too).
3. The pixels are filled with solid grey. Not blurred or pixelated: blur can
   sometimes be reversed or still identify someone.

Masks are computed on a downscaled copy (long side `work_size`) and scaled up,
which is plenty for a grey fill and keeps it fast on a CPU.

Nothing here is perfect: tiny people far away, reflections and photos of
photos can be missed. The collection report lists how many people were masked
per photo so a human can spot-check before sharing anything.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MODEL = "facebook/mask2former-swin-large-coco-instance"
PERSON_LABEL = "person"
GREY = (128, 128, 128)


@dataclass(frozen=True)
class MaskSettings:
    threshold: float = 0.25  # instance score above which a "person" is masked
    work_size: int = 1024  # long side of the copy the model sees
    grow: float = 0.08  # mask margin, as a share of the person's size (sqrt of area)
    min_grow_px: int = 4  # at work_size


@dataclass
class MaskResult:
    image: object  # PIL.Image, people filled with grey
    people: int  # person instances masked
    masked_fraction: float  # share of the image that is grey now


def grow_mask(mask: np.ndarray, px: int) -> np.ndarray:
    """Binary dilation by `px` pixels (square neighbourhood), numpy only."""
    if px <= 0:
        return mask
    from scipy.ndimage import binary_dilation

    return binary_dilation(mask, structure=np.ones((3, 3), bool), iterations=px)


def instance_margin(mask: np.ndarray, s: MaskSettings) -> int:
    return max(s.min_grow_px, int(round(s.grow * np.sqrt(mask.sum()))))


def apply_mask(image, mask: np.ndarray):
    """Fill `mask` (any size; scaled to the image) with solid grey. Returns a new RGB image."""
    from PIL import Image

    im = image.convert("RGB")
    if not mask.any():
        return im
    m = Image.fromarray(mask.astype(np.uint8) * 255).resize(im.size, Image.NEAREST)
    out = im.copy()
    out.paste(Image.new("RGB", im.size, GREY), mask=m)
    return out


class PersonMasker:
    def __init__(self, model: str = MODEL, settings: MaskSettings = MaskSettings()):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.torch, self.settings = torch, settings
        self.processor = AutoImageProcessor.from_pretrained(model)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.person = labels[PERSON_LABEL]

    def person_mask(self, image) -> tuple[np.ndarray, int]:
        """(boolean mask at work size, number of people)."""
        s = self.settings
        im = image.convert("RGB")
        scale = s.work_size / max(im.size)
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)))
        inputs = self.processor(images=im, return_tensors="pt")
        with self.torch.inference_mode():
            out = self.model(**inputs)
        res = self.processor.post_process_instance_segmentation(
            out, threshold=s.threshold, target_sizes=[(im.height, im.width)], return_binary_maps=True
        )[0]
        seg = res["segmentation"]
        mask = np.zeros((im.height, im.width), bool)
        people = 0
        if seg is None:
            return mask, 0
        seg = seg.numpy() if hasattr(seg, "numpy") else np.asarray(seg)
        for i, info in enumerate(res["segments_info"]):
            if info["label_id"] != self.person:
                continue
            m = seg[i].astype(bool) if seg.ndim == 3 else seg == info["id"]
            if not m.any():
                continue
            people += 1
            mask |= grow_mask(m, instance_margin(m, s))
        return mask, people

    def mask(self, image) -> MaskResult:
        mask, people = self.person_mask(image)
        return MaskResult(apply_mask(image, mask), people, float(mask.mean()))
