"""Read GeoGuessr-style clues from a photo with a local vision-language model.

GeoGuessr players find the country from small details: the script and
language on signs, which side cars drive on, road line colours, the shape of
utility poles and bollards, licence plates, plants, soil and buildings. A
vision-language model (VLM) can read many of the same details. This module
asks a small open VLM, running on your own machine, to:

1. list the clues it sees in the photo (shown to the user, so a person can
   check the reasoning), and then
2. name the country. Instead of keeping only the single country it writes, we
   read the model's probability for every country name at that point, which
   gives a full country distribution (a "prior").

`ClueReranker` then uses that prior to reorder the candidates of the `auto`
method (see router.py): street-photo matches and GeoCLIP points in countries
the clues support move up.

Model: Qwen3.5-2B (Apache-2.0, ~4.5 GB download, runs on CPU). Any Qwen3.5
size works with `model_id=`; the 4B one reads text better but is ~2x slower.
The clue checklist below is written from general GeoGuessr knowledge; no text
is copied from community guides.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field

import numpy as np

DEFAULT_MODEL = "Qwen/Qwen3.5-2B"
EPS = 1e-12

CLUE_PROMPT = """You are an expert GeoGuessr player. Work out where this photo was taken.
Check each kind of clue below. Write one short line only for clues you can actually see. Do not write lines about things that are not visible, and never invent text.
- Text: readable words, script (Latin, Cyrillic, Arabic, Thai, Hangul, Devanagari...), language, phone numbers, web domains
- Signs: shape and colours of road signs, direction signs, chevrons, street name plates
- Road: driving side, centre and edge line colours, dashed or solid, surface, kerbs
- Poles and bollards: utility pole material and shape, crossbars, bollard shape and colours
- Vehicles and plates: licence plate colours and shape, typical vehicles
- Nature: trees, crops, soil colour, terrain, climate
- Buildings: architecture, roofs, walls, fences
- Other: flags, landmarks, clothing
End with the line "Country:" followed by the most likely country."""

ANSWER_CUE = "Country:"

# The same checklist, but the readable text is copied out first (one pass instead of two).
# scripts/cache_clue_text.py checks whether that hurts the country answer.
CLUE_TEXT_PROMPT = CLUE_PROMPT.replace(
    "Check each kind of clue below.",
    'First write a line "Transcript:" followed by every readable word in the photo exactly as written '
    "(signs, shop names, labels), or NONE if there is no readable text. "
    "Then check each kind of clue below.",
)


def split_transcript(reading: str) -> tuple[str, str]:
    """(transcribed text, clue lines) from an answer to CLUE_TEXT_PROMPT."""
    import re

    m = re.search(r"\**transcript\**:\**[ \t]*", reading, re.IGNORECASE)
    if not m:
        return "", reading.strip()
    kinds = r"text|signs?|road|poles|vehicles|nature|buildings|other|country|clues"
    rest = reading[m.end():]
    end = re.search(rf"\n\s*[-*]*\s*\**({kinds})\b[^\n:]*:", rest, re.IGNORECASE)
    text, clues = (rest[: end.start()], rest[end.start():]) if end else (rest, "")
    return clean_text(text), (reading[: m.start()] + clues).strip()


def clean_text(text: str) -> str:
    """Transcribed lines without repeats (small models loop) and without "NONE"."""
    lines = [l.strip() for l in text.splitlines()]
    return "\n".join(dict.fromkeys(l for l in lines if l and l.strip(" .*-").upper() != "NONE"))


def all_country_codes() -> list[str]:
    """ISO codes of every country in the offline reverse-geocoding table."""
    import reverse_geocoder as rg

    path = os.path.join(os.path.dirname(rg.__file__), "rg_cities1000.csv")
    with open(path, encoding="utf-8") as f:
        return sorted({row["cc"] for row in csv.DictReader(f)})


def answer_name(code: str) -> str:
    """How a country is written after "Country:" (no leading "the")."""
    from .country import country_label

    name = country_label(code)
    return name[4:] if name.startswith("the ") else name


@dataclass
class ClueReading:
    clues: str  # the model's clue lines, as written
    country_p: dict[str, float]  # ISO code -> probability, sums to 1
    top: list[tuple[str, float]] = field(default_factory=list)  # 5 most likely

    def __post_init__(self):
        if not self.top:
            self.top = sorted(self.country_p.items(), key=lambda kv: -kv[1])[:5]


class _Trie:
    """Token prefix tree of all country names, to score multi-token names."""

    def __init__(self):
        self.children: dict[int, _Trie] = {}
        self.codes: list[str] = []  # every country whose name passes through here
        self.ends: str | None = None  # country whose name ends exactly here

    def add(self, tokens: list[int], code: str) -> None:
        node = self
        for t in tokens:
            node.codes.append(code)
            node = node.children.setdefault(t, _Trie())
        node.codes.append(code)
        node.ends = code


class ClueReader:
    """Run a local Qwen3.5 VLM to read clues and score every country."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        max_side: int = 640,
        max_new_tokens: int = 128,
        expand_min_p: float = 0.01,
        max_expansions: int = 3,
        threads: int | None = None,
    ):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        # bfloat16 is ~1.5x faster than float32 on CPU here and halves memory.
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).eval()
        self.max_side, self.max_new_tokens = max_side, max_new_tokens
        self.expand_min_p, self.max_expansions = expand_min_p, max_expansions
        self.codes = all_country_codes()
        tok = self.processor.tokenizer
        self.trie = _Trie()
        for c in self.codes:
            self.trie.add(tok.encode(" " + answer_name(c), add_special_tokens=False), c)

    def _prompt(self, image, text: str = CLUE_PROMPT):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        return self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)

    def _inputs(self, text: str, image):
        return self.processor(text=[text], images=[image], return_tensors="pt")

    def _next_token_p(self, text: str, image) -> np.ndarray:
        with self.torch.no_grad():
            out = self.model(**self._inputs(text, image), logits_to_keep=1)
        return out.logits[0, -1].float().softmax(-1).numpy()

    def _score_countries(self, prefix: str, image, direct: bool = False) -> dict[str, float]:
        """Probability of each country name right after `prefix` (which ends in "Country:")."""
        tok = self.processor.tokenizer
        mass = dict.fromkeys(self.codes, 0.0)
        p = self._next_token_p(prefix, image)
        # Breadth-first over the name trie. Where one token is shared by several
        # names ("United", "South", "Saint"), run one more step to split it, but
        # only for the most likely few, to keep it fast on CPU.
        frontier = [(self.trie, p, prefix, 1.0)]
        expansions = 0
        while frontier:
            node, p, text, scale = frontier.pop(0)
            if node.ends is not None and node is not self.trie:
                # The name could end here ("Guinea") or continue ("Guinea-Bissau").
                cont = sum(float(p[t]) for t in node.children)
                mass[node.ends] += scale * max(0.0, 1.0 - cont)
            for t, child in sorted(node.children.items(), key=lambda kv: -p[kv[0]]):
                pm = scale * float(p[t])
                distinct = set(child.codes)
                if len(distinct) == 1:
                    mass[child.codes[0]] += pm
                elif pm >= self.expand_min_p and expansions < self.max_expansions:
                    expansions += 1
                    t_text = text + tok.decode([t])
                    frontier.append((child, self._next_token_p(t_text, image), t_text, pm))
                else:
                    for c in distinct:  # not worth a model step: split evenly
                        mass[c] += pm / len(distinct)
        total = sum(mass.values())
        return {c: v / total for c, v in mass.items()}

    def _image(self, image):
        im = image.convert("RGB")
        im.thumbnail((self.max_side, self.max_side))
        return im

    def transcribe(self, image, max_side: int = 1024, max_new_tokens: int = 96) -> str:
        """The readable text in the photo, one item per line ("" if there is none)."""
        from .photo_text import TRANSCRIBE_PROMPT

        im = image.convert("RGB")
        im.thumbnail((max_side, max_side))
        inputs = self._inputs(self._prompt(im, TRANSCRIBE_PROMPT), im)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1)
        text = self.processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return clean_text(text)

    def read(self, image, with_direct: bool = False,
             prompt_text: str = CLUE_PROMPT) -> ClueReading | tuple[ClueReading, dict]:
        """Clues and country probabilities for one PIL image.

        with_direct=True also returns the country probabilities when the model
        answers straight away, without listing clues first (for comparison).
        """
        im = self._image(image)
        prompt = self._prompt(im, prompt_text)
        tok = self.processor.tokenizer
        inputs = self._inputs(prompt, im)
        with self.torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                stop_strings=[ANSWER_CUE],
                tokenizer=tok,
            )
        clues = tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        if ANSWER_CUE in clues:
            clues = clues[: clues.index(ANSWER_CUE)]
        clues = clues.rstrip()
        reading = ClueReading(clues, self._score_countries(f"{prompt}{clues}\n{ANSWER_CUE}", im))
        if with_direct:
            return reading, self._score_countries(f"{prompt}{ANSWER_CUE}", im)
        return reading


# --- Using the prior --------------------------------------------------------------


@dataclass(frozen=True)
class ClueWeights:
    """How much to trust the clue reader.

    weight: exponent on the clue prior (0 = ignore clues).
    smooth: share of probability spread evenly over all countries first, so
            one wrong clue reading can't rule out the right country entirely.
    """

    weight: float = 1.0
    smooth: float = 0.1


# Picked by 2-fold cross-validation (scripts/eval_clues.py, results/clues/).
# Street photos: a light touch helps (+51 GeoGuessr points on 184 OSV-5M photos).
# Everyday photos: the clue prior hurt (-34 on 237 Im2GPS photos), so it is off.
DEFAULT_CLUE_WEIGHTS = {
    "street": ClueWeights(weight=0.25, smooth=0.02),
    "everyday": ClueWeights(weight=0.0, smooth=0.1),
}


def smoothed(prior: dict[str, float], codes, smooth: float) -> np.ndarray:
    """Prior as an array over `codes`, mixed with a uniform distribution."""
    p = np.array([prior.get(c, 0.0) for c in codes], dtype=np.float64)
    p = p / max(p.sum(), EPS)
    return (1 - smooth) * p + smooth / len(codes)


def neighbour_weights(prior: dict[str, float], neighbour_cc, w: ClueWeights) -> np.ndarray:
    """Multiplier for each street-photo match, from the country it lies in."""
    codes = sorted(prior)
    p = dict(zip(codes, smoothed(prior, codes, w.smooth)))
    floor = w.smooth / len(codes)
    return np.array([p.get(c, floor) for c in neighbour_cc]) ** w.weight
