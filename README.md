# image-location-search

Guess where a photo was taken, as accurately as possible. Inspired by GeoGuessr.

It started as a simple baseline (GeoCLIP) and is improved step by step, each change measured on the same 500 test photos.

| Version | Median error | Avg GeoGuessr score | Correct country | Within 2500 km | Speed (CPU) |
|---|---|---|---|---|---|
| Baseline: GeoCLIP | 748 km | 2,579 | 49.2% | 75.0% | 0.43 s/img |
| **+ StreetCLIP country reranking (default)** | **714 km** | **2,688** | **53.4%** | **79.0%** | 1.39 s/img |
| + CLIP country reranking (tried, not used) | 829 km | 2,527 | 50.2% | 74.0% | 0.42 s/img |

## How it works

1. **Photo GPS (EXIF).** Phones and cameras often save the exact GPS position inside the photo file. If it's there, we use it directly. It's exact, but most photos shared online have it removed.
2. **AI guess (GeoCLIP).** Otherwise, [GeoCLIP](https://github.com/VicenteVivan/geo-clip) (NeurIPS 2023) looks at the image. It turns the photo into a vector with a CLIP vision model, compares it with vectors for 100,000 places on Earth, and returns the closest matches with a probability for each.
3. **Second opinion on the country (StreetCLIP).** GeoCLIP often has the right answer among its top guesses but not first. [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP), a CLIP model fine-tuned on street-view photos, scores every country ("A Street View photo in Japan."). We re-rank GeoCLIP's top 1,000 candidate points by combining GeoCLIP's probability for each point, GeoCLIP's total probability for that point's country, and StreetCLIP's probability for that country (see `src/geolocate/rerank.py`).
4. **Readable output.** The coordinates are turned into the nearest town, region and country (offline lookup, so photos never leave your machine), plus a Google Maps link.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[eval,dev]"
```

On a CPU-only machine you can save ~5 GB by installing CPU PyTorch first:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.
The first run downloads the CLIP backbone and StreetCLIP (~1.7 GB each) from Hugging Face.

**Licence note:** StreetCLIP is CC BY-NC 4.0 (non-commercial use only). For commercial use, run with `--method geoclip`.

## Use

```bash
geolocate photo.jpg
geolocate photo.jpg --top-k 5 --json
geolocate photo.jpg --ignore-exif   # force the AI guess even if GPS is present
geolocate photo.jpg --method geoclip   # baseline only (faster, no StreetCLIP)
```

Example (an OSV-5M street photo with no GPS data):

```
  -24.63453, 31.54175  (model guess, confidence 2.4%)
  Near: Thulamahashi, Limpopo, South Africa
  Map:  https://www.google.com/maps?q=-24.634535,31.541748
  Other guesses:
    2. 6.5227, 81.6806  2.4%  Wattegama, Uva, Sri Lanka
    3. -19.1140, -55.4974  1.6%  Rio Verde de Mato Grosso, Mato Grosso do Sul, Brazil
```

From Python:

```python
from geolocate import locate
loc = locate("photo.jpg")
print(loc.lat, loc.lon, loc.place, loc.map_url)
```

## Phone demo

A web page where you upload a photo and see the guesses on a map. See [demo/README.md](demo/README.md) to run it locally or host it privately for free on Hugging Face.

## Measure accuracy

We test on [OSV-5M](https://huggingface.co/datasets/osv5m/osv5m), 5 million street-level photos with known GPS from Mapillary. Its test set is 210K images; we take a fixed random sample of 500 (seed 0).

```bash
python scripts/prepare_osv5m.py -n 500        # ~1 min, pulls only the sampled photos
python scripts/evaluate.py --method geoclip --out results/baseline
python scripts/evaluate.py --method streetclip --out results/country_rerank/streetclip
```

The reranking weights were chosen on a **separate** sample of 500 OSV-5M test photos (seed 1, no overlap with the 500 we report on), so the test photos never influenced any setting:

```bash
python scripts/prepare_osv5m.py -n 500 --seed 1 --out data/osv5m_tune --exclude data/osv5m_sample/labels.csv
python scripts/tune_rerank.py --data data/osv5m_tune   # ~12 min of model runs, then a grid search in seconds
```

Scoring follows the geolocation research standard: distance between the guess and the truth, and the share of guesses within 1 / 25 / 200 / 750 / 2500 km (street / city / region / country / continent). We also report the average GeoGuessr score (5000 × e^(−km/1492.7), max 5000).

### Baseline results (500 OSV-5M test photos, CPU)

| Metric | Value |
|---|---|
| Median error | 748 km |
| Avg GeoGuessr score (max 5000) | 2,579 |
| Correct country | 49.2% |
| Within 1 km (street) | 0.0% |
| Within 25 km (city) | 1.2% |
| Within 200 km (region) | 14.6% |
| Within 750 km (country) | 50.0% |
| Within 2500 km (continent) | 75.0% |
| Best of top-5 guesses, median error | 393 km |
| Speed | 0.43 s/image on 4 CPU cores |

Full output: [`results/baseline/`](results/baseline/) (per-image predictions in `predictions.csv`).

**What this tells us**
- It usually gets the continent and about half the time the country, but almost never the city. OSV-5M is hard: many photos are rural roads with few clues.
- The right answer is often among the top 5 guesses (393 km vs 748 km median), so a smarter way of choosing between guesses could help a lot.
- Confidence is meaningful: the more confident half has about half the median error of the less confident half.

### Country reranking results (same 500 photos)

| Metric | Baseline | + StreetCLIP reranking |
|---|---|---|
| Median error | 748 km | 714 km |
| Avg GeoGuessr score | 2,579 | 2,688 (+109) |
| Correct country | 49.2% | 53.4% |
| Within 25 km (city) | 1.2% | 1.8% |
| Within 200 km (region) | 14.6% | 16.0% |
| Within 750 km (country) | 50.0% | 51.6% |
| Within 2500 km (continent) | 75.0% | 79.0% |
| Speed | 0.43 s/image | 1.39 s/image |

Full output: [`results/country_rerank/`](results/country_rerank/) (tuning grid in `tuning.json`).

**What this tells us**
- A real but modest gain: +109 GeoGuessr points per photo (95% bootstrap interval +13 to +209). The top guess changed on 176 of 500 photos: 98 got closer, 78 got further.
- Most of the gain is in getting the country and continent right, which is what the classifier is good at.
- StreetCLIP alone picks the right country 44% of the time, GeoCLIP alone 45% (tuning set); combined, 53-54%. They make different mistakes, which is why combining helps.
- Plain CLIP as the country classifier looked slightly better on the tuning set but was worse on the test set, so it is not used. Lesson: a small gain on 500 photos can be noise.
- The reported "confidence" after reranking does not yet track accuracy (the more confident half is worse). Something to fix before showing confidence in a demo.

## Ideas for next steps

- Read text and signs in the photo (OCR) to pin down country and city.
- Calibrate the reranked confidence so it means something again.
- Use a stronger country model (e.g. a vision-language model) or train a small classifier on OSV-5M training photos.
- Combine several models (ensemble).

## Project layout

```
src/geolocate/
  exif.py      read GPS from photo metadata
  model.py     GeoCLIP wrapper (batched, CPU or GPU)
  country.py   zero-shot country classifier (StreetCLIP or CLIP)
  rerank.py    combine GeoCLIP guesses with the country classifier
  geo.py       distances, GeoGuessr score, reverse geocoding, map links
  cli.py       the `geolocate` command
scripts/
  prepare_osv5m.py   download the evaluation sample
  evaluate.py        score the model (--method geoclip | streetclip | clip)
  tune_rerank.py     choose reranking weights on a separate tuning sample
tests/               unit tests (run with `pytest`)
```

## Credits

- GeoCLIP: Vivanco Cepeda, Nayak, Shah. *GeoCLIP: Clip-Inspired Alignment between Locations and Images for Effective Worldwide Geo-localization*, NeurIPS 2023 (MIT license).
- StreetCLIP: Haas, Alberti, Skreta. *Learning Generalized Zero-Shot Learners for Open-Domain Image Geolocalization*, 2023 (CC BY-NC 4.0).
- OSV-5M: Astruc et al., CVPR 2024 (images CC-BY-SA, from Mapillary).
- Reverse geocoding: GeoNames via `reverse_geocoder`.
