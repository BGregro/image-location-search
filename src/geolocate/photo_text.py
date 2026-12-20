"""Read the text inside a photo (signs, labels, captions) for location clues.

Two readers, same interface (`read(image) -> str`):

- `TesseractReader`: classic OCR (needs the `tesseract` program and the
  `pytesseract` package). Fast, good on scanned pages and big signs, poor on
  small text in photos.
- `VLMTextReader`: asks the local Qwen3.5 vision-language model already used
  by clues.py to transcribe the text it can read. Much better on small, angled
  text (shelf labels, shop signs), ~10-40 s per tile on a CPU. The photo is
  read whole and in overlapping tiles, so small text is seen at a usable size.

Photos are always masked (masking.py) before they get here. The raw text is
only passed to doc_clues.read_clues, which keeps place names, countries and
dates; the transcript itself is not saved.
"""

from __future__ import annotations

TRANSCRIBE_PROMPT = (
    "Transcribe every word of readable text in this image exactly as written: signs, labels, "
    "captions, screens. One item per line. Do not describe the image and do not guess "
    "unreadable text. If there is no readable text, answer NONE."
)


def tiles(image, grid: int = 2, overlap: float = 0.15):
    """The whole image, then grid x grid overlapping crops."""
    w, h = image.size
    out = [image]
    if grid > 1:
        tw, th = w / grid, h / grid
        for r in range(grid):
            for c in range(grid):
                x0, y0 = max(0, (c - overlap) * tw), max(0, (r - overlap) * th)
                x1, y1 = min(w, (c + 1 + overlap) * tw), min(h, (r + 1 + overlap) * th)
                out.append(image.crop((int(x0), int(y0), int(x1), int(y1))))
    return out


class TesseractReader:
    def __init__(self, langs: str = "eng+por+spa+fra+deu"):
        import pytesseract

        avail = set(pytesseract.get_languages(config=""))
        self.langs = "+".join(l for l in langs.split("+") if l in avail) or "eng"
        self.pt = pytesseract

    def read(self, image) -> str:
        from PIL import ImageOps

        im = ImageOps.grayscale(image.convert("RGB"))
        if max(im.size) < 2000:  # small text reads better upscaled
            im = im.resize((im.width * 2, im.height * 2))
        return self.pt.image_to_string(im, lang=self.langs, config="--psm 11")


class VLMTextReader:
    def __init__(self, model_id: str | None = None, max_side: int = 1024, grid: int = 3,
                 max_new_tokens: int = 200, threads: int | None = None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from .clues import DEFAULT_MODEL

        if threads:
            torch.set_num_threads(threads)
        model_id = model_id or DEFAULT_MODEL
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).eval()
        self.max_side, self.grid, self.max_new_tokens = max_side, grid, max_new_tokens

    def _one(self, image) -> str:
        im = image.convert("RGB")
        scale = self.max_side / max(im.size)  # small tiles are enlarged: tiny text needs pixels
        im = im.resize((round(im.width * scale), round(im.height * scale)))
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": TRANSCRIBE_PROMPT}]}]
        prompt = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                    enable_thinking=False)
        inputs = self.processor(text=[prompt], images=[im], return_tensors="pt")
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      repetition_penalty=1.1)
        text = self.processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        lines = [l for l in text.splitlines() if l.strip() and l.strip().upper() != "NONE"]
        return "\n".join(dict.fromkeys(lines))  # drop repeats (small models loop)

    def read(self, image) -> str:
        return "\n".join(self._one(t) for t in tiles(image, self.grid))


def make_reader(kind: str):
    """'tesseract', 'vlm', or 'none' (returns None)."""
    if kind == "tesseract":
        return TesseractReader()
    if kind == "vlm":
        return VLMTextReader()
    if kind == "none":
        return None
    raise ValueError(f"unknown photo text reader {kind!r}")
