# Several photos of one place

Question: if we have several photos known to be from the same place, can we
locate that place better than with one photo? Code: `src/geolocate/same_place.py`
(command `geolocate-place`). Evaluation: `scripts/eval_same_place.py`.

## Test data

OSV-5M photos come from Mapillary "sequences" (a camera taking a photo every
few metres while someone drives or walks). We took 300 test-set sequences and
from each picked 5 photos all within 5 km of each other
(`scripts/prepare_osv5m_places.py`): 100 places to choose settings, 200 to
report on. The answer is always photo 1's true position; photos 2 to 5 are
added as help. The 1-photo row is the normal `auto` method.

```bash
python scripts/prepare_osv5m_places.py                         # ~3 min, 1,500 photos
python scripts/cache_candidates.py --data data/osv5m_places    # ~100 min on 4 CPUs
python scripts/eval_same_place.py --out results/same_place     # ~5 min
```

## Ways of combining that were compared

- **most confident**: run each photo alone, keep the guess the model is most sure of.
- **pool**: add up the photos' candidate locations (like one big vote).
- **combine** (the one used): multiply them, i.e. a place must fit photo 1
  *and* photo 2 *and* ...; each photo's say is capped from below by a small
  floor, so a photo that fits nowhere near the answer is ignored rather than
  allowed to veto it.

"One of the photos is from a different place" swaps one photo for a photo of
another test place, to see how much a wrong photo hurts.


| Photos used | GeoGuessr avg | Median error | Within 1 km | Within 25 km | Within 200 km | Correct country |
|---|---|---|---|---|---|---|
| one photo, 1 photo | 3,574 | 173.2 km | 0.0% | 24.5% | 52.5% | 74.0% |
| most confident, 2 photos | 3,678 | 153.6 km | 0.0% | 28.0% | 54.0% | 77.5% |
| pool, 2 photos | 3,730 | 146.9 km | 0.0% | 28.5% | 54.5% | 78.0% |
| combine, 2 photos | 3,668 | 165.0 km | 0.0% | 26.5% | 53.5% | 77.5% |
| most confident, 3 photos | 3,721 | 141.9 km | 0.0% | 27.0% | 54.5% | 77.0% |
| pool, 3 photos | 3,751 | 136.3 km | 0.0% | 27.5% | 54.5% | 78.5% |
| combine, 3 photos | 3,738 | 134.4 km | 0.0% | 26.0% | 54.5% | 77.0% |
| most confident, 5 photos | 3,821 | 110.0 km | 0.0% | 30.0% | 58.0% | 80.0% |
| pool, 5 photos | 3,797 | 111.5 km | 0.0% | 30.0% | 57.0% | 78.5% |
| combine, 5 photos | 3,832 | 126.3 km | 0.0% | 26.5% | 55.5% | 79.0% |
| **One of the photos is from a different place:** | | | | | | |
| most confident, 3 photos | 2,668 | 543.9 km | 0.0% | 22.5% | 41.5% | 53.5% |
| pool, 3 photos | 3,573 | 167.2 km | 0.0% | 28.0% | 52.5% | 74.5% |
| combine, 3 photos | 3,677 | 165.0 km | 0.0% | 26.0% | 53.5% | 77.5% |
| most confident, 5 photos | 3,011 | 224.5 km | 0.0% | 25.0% | 49.0% | 60.0% |
| pool, 5 photos | 3,802 | 121.2 km | 0.0% | 29.5% | 56.5% | 79.0% |
| combine, 5 photos | 3,831 | 125.2 km | 0.0% | 26.0% | 55.5% | 79.5% |

Gain in GeoGuessr points over one photo (95% bootstrap interval):

- most confident, 2 photos: -46 to +259
- most confident, 3 photos: -13 to +319
- most confident, 5 photos: +63 to +434
- pool, 2 photos: +17 to +302
- pool, 3 photos: +19 to +341
- pool, 5 photos: +51 to +400
- combine, 2 photos: -33 to +220
- combine, 3 photos: +11 to +321
- combine, 5 photos: +69 to +442

Settings (tuned on 100 separate places): `{'pool': {'radius_km': 10.0, 'broad_km': 1000.0, 'broad_weight': 1.0, 'floor': 0.001}, 'combine': {'radius_km': 25.0, 'broad_km': 250.0, 'broad_weight': 0.1, 'floor': 0.001}}`

## What this tells us

- More photos help, steadily: 5 photos gain about +260 GeoGuessr points per
  place (95% interval +69 to +442) and cut the median error from 173 to 126 km.
  Getting the country right goes from 74% to 79%.
- **Combine is the safest choice.** With one wrong photo in the set it loses
  nothing (3,831 vs 3,832), while "most confident" falls apart (3,011, worse
  than one photo) because a wrong photo can be confidently wrong. Pool is in
  between: fine with 5 photos, hurt with 3.
- City-level hits (within 25 km) barely improve (24.5% to 26.5%). The photos
  of one sequence are nearly the same view of the same road, so they tend to
  make the *same* mistakes. Photos from really different angles (a street, a
  shop sign, a building) should give more independent evidence and likely help
  more, but we have no labelled set like that to prove it.
- The gains are modest on 200 places and the intervals are wide; the order
  pool vs combine at 2-3 photos is within noise.
