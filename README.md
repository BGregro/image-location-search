# image-location-search

Guess where a photo was taken, as accurately as possible. Inspired by GeoGuessr.

This is the **baseline**: a simple, working system to measure future improvements against.

## How it works

1. **Photo GPS (EXIF).** Phones and cameras often save the exact GPS position inside the photo file. If it's there, we use it directly. It's exact, but most photos shared online have it removed.
2. **AI guess (GeoCLIP).** Otherwise, [GeoCLIP](https://github.com/VicenteVivan/geo-clip) (NeurIPS 2023) looks at the image. It turns the photo into a vector with a CLIP vision model, compares it with vectors for 100,000 places on Earth, and returns the closest matches with a probability for each.
3. **Readable output.** The coordinates are turned into the nearest town, region and country (offline lookup, so photos never leave your machine), plus a Google Maps link.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[eval,dev]"
```

On a CPU-only machine you can save ~5 GB by installing CPU PyTorch first:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.
The first run downloads the CLIP backbone (~1.7 GB) from Hugging Face.

## Use

```bash
geolocate photo.jpg
geolocate photo.jpg --top-k 5 --json
geolocate photo.jpg --ignore-exif   # force the AI guess even if GPS is present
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
python scripts/evaluate.py --out results/baseline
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

## Ideas for next steps

- Read text and signs in the photo (OCR) to pin down country and city.
- Guess the country first, then search within it.
- Re-rank GeoCLIP's top guesses with a second model (e.g. StreetCLIP or a vision-language model).
- Combine several models (ensemble).

## Project layout

```
src/geolocate/
  exif.py      read GPS from photo metadata
  model.py     GeoCLIP wrapper (batched, CPU or GPU)
  geo.py       distances, GeoGuessr score, reverse geocoding, map links
  cli.py       the `geolocate` command
scripts/
  prepare_osv5m.py   download the evaluation sample
  evaluate.py        score the model
tests/               unit tests (run with `pytest`)
```

## Credits

- GeoCLIP: Vivanco Cepeda, Nayak, Shah. *GeoCLIP: Clip-Inspired Alignment between Locations and Images for Effective Worldwide Geo-localization*, NeurIPS 2023 (MIT license).
- OSV-5M: Astruc et al., CVPR 2024 (images CC-BY-SA, from Mapillary).
- Reverse geocoding: GeoNames via `reverse_geocoder`.
