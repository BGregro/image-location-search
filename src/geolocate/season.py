"""Does the season and weather in a photo fit the time someone was there?

A photo often shows roughly what time of year it is: snow, bare trees, autumn
colours, lush green. On its own that says little about the place. It becomes a
clue once we know *when* a place was visited (trips.py) or when the photo was
taken: a snowy photo fits a January stay and not a July one.

1. `SeasonReader` turns CLIP image features into two readings: the outdoor
   temperature the scene looks like, and the odds of snow on the ground. Two small
   linear models (season.npz), trained on dated street photos and the measured
   weather of their day (scripts/prepare_season_set.py, train_season.py).
2. `Climate` holds the usual temperature and snow of every 1 degree cell by month.
3. `SeasonReading.fit(place, days)` compares how well the reading fits the days
   someone was there with how well it fits that same place over a whole year:

       fit = average over the stays of L(photo | place, day)
             ---------------------------------------------------
             average over the 12 months of L(photo | place, month)

   Above 1, the documented stays explain the photo better than any random day
   there would. This is deliberate:
   - It is an *average* over the stays, not the best one. A place visited in
     every month always has some stay that fits, so its fit comes out near 1.
   - Places without seasons (the tropics) come out near 1 by themselves.
   - Whether the photo suits the place's climate at all is not counted again:
     the location models already see that.

Indoor photos show no season, so callers skip them.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SNOW_M = 0.005  # metres of water: ~3-5 cm of snow, enough to see
MAX_FIT = 4.0  # one reading never moves the odds by more than this, up or down


class Climate:
    """Usual temperature (deg C) and share of days with snow, by place and day of the year."""

    def __init__(self):
        z = np.load(HERE / "climate.npz")
        self.temp, self.snow = z["temp"].astype(np.float32), z["snow"].astype(np.float32) / 100

    def at(self, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
        """The 12 monthly values of the place's cell."""
        i, j = int(round(90 - lat)), int(round(lon % 360)) % 360
        return self.temp[:, i, j], self.snow[:, i, j]

    def on(self, lat: float, lon: float, days: list[date]) -> tuple[np.ndarray, np.ndarray]:
        """Values on given days, straight lines between mid-months."""
        t, s = self.at(lat, lon)
        x = np.array([d.month - 1 + (d.day - 15) / 30 for d in days])
        lo = np.floor(x).astype(int)
        f = x - lo
        return t[lo % 12] * (1 - f) + t[(lo + 1) % 12] * f, s[lo % 12] * (1 - f) + s[(lo + 1) % 12] * f


@lru_cache(maxsize=1)
def climate() -> Climate:
    return Climate()


@dataclass(frozen=True)
class SeasonReading:
    """What the photos look like: temperature +- sd, and how much likelier with snow than without."""

    temp: float
    sd: float
    snow_ratio: float
    prior_temp: float  # mean and sd of the training photos' temperatures, divided out
    prior_sd: float

    def likelihood(self, temp, snow) -> np.ndarray:
        """L(photo | temperature, chance of snow), up to a constant."""
        temp, snow = np.asarray(temp, float), np.asarray(snow, float)
        z = -0.5 * ((temp - self.temp) / self.sd) ** 2 + 0.5 * ((temp - self.prior_temp) / self.prior_sd) ** 2
        return np.exp(z) * (1 - snow + snow * self.snow_ratio)

    def fit(self, lat: float, lon: float, days: list[date], temp=None, snow=None) -> float:
        """How much better the days fit than the place's average month, within 1/MAX_FIT..MAX_FIT.

        temp, snow: the measured weather on those days. Only train_season.py uses them: they
        did not beat the usual climate."""
        c = climate()
        t, s = c.on(lat, lon, days)
        t = t if temp is None else np.where(np.isnan(temp), t, temp)
        s = s if snow is None else np.where(np.isnan(snow), s, snow)
        year = float(self.likelihood(*c.at(lat, lon)).mean())
        return float(np.clip(self.likelihood(t, s).mean() / max(year, 1e-12), 1 / MAX_FIT, MAX_FIT))

    @property
    def text(self) -> str:
        look = "cold" if self.temp < 5 else "cool" if self.temp < 14 else "mild" if self.temp < 21 else "warm"
        return look + (", snow on the ground" if self.snow_ratio > 5 else "")


class SeasonReader:
    def __init__(self, path=HERE / "season.npz"):
        z = np.load(path)
        self.z = {k: z[k] for k in z.files}

    def outdoors(self, features: np.ndarray) -> np.ndarray:
        """Which photos look taken outdoors (CLIP's own text comparison)."""
        return np.atleast_2d(features).astype(float) @ self.z["outdoor_w"] > 0

    def read(self, features) -> SeasonReading | None:
        """Reading for a group: its outdoor photos together, or None if it has none."""
        x = np.stack(list(features))
        x = x[self.outdoors(x)]
        return self(x) if len(x) else None

    def __call__(self, features: np.ndarray) -> SeasonReading:
        """One reading from the CLIP features of one or more photos of the same moment (averaged)."""
        z, x = self.z, np.atleast_2d(features).astype(float)
        temp = float((x @ z["temp_w"] + z["temp_b"]).mean())
        logodds = float((x @ z["snow_w"] + z["snow_b"]).mean())
        ratio = float(np.exp(np.clip(logodds - z["snow_prior"], -5, 5)))
        return SeasonReading(temp, float(z["temp_sd"]), ratio, float(z["prior_temp"]), float(z["prior_sd"]))


class ClipFeatures:
    """CLIP ViT-L/14 image features (768-d, length 1): the encoder GeoCLIP already uses."""

    def __init__(self, normalise: bool = True):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        name = "openai/clip-vit-large-patch14"
        self.torch, self.model = torch, CLIPModel.from_pretrained(name).eval()
        self.processor = CLIPProcessor.from_pretrained(name)
        self.normalise = normalise

    def __call__(self, images, batch: int = 8) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(images), batch):
                px = self.processor(images=images[i : i + batch], return_tensors="pt")["pixel_values"]
                f = self.model.get_image_features(pixel_values=px)
                f = f if isinstance(f, self.torch.Tensor) else f.pooler_output
                out.append((f / f.norm(dim=-1, keepdim=True) if self.normalise else f).numpy())
        return np.concatenate(out).astype(np.float32)
