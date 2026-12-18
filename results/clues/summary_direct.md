# Clue reading: does it help? (prior: direct, clues.jsonl)

## osv5m_sample (184 photos, 184 routed as street photos)

| | GeoGuessr avg | Median km | Country | ≤25 km | ≤200 km | ≤750 km |
|---|---|---|---|---|---|---|
| auto (current default) | 4,090 | 69.0 | 82.6% | 31.5% | 63.6% | 84.2% |
| auto + clues (2-fold CV) | 4,121 | 68.0 | 83.2% | 32.1% | 64.1% | 84.8% |
| auto + clues, best weight picked on these same photos (optimistic) | 4,121 | 68.0 | 83.2% | 32.1% | 64.1% | 84.8% |

GeoGuessr gain per photo: +31.2 (95% bootstrap CI +0.0 to +88.1).
Clue reader alone names the right country: 36.4% after listing clues, 38.0% answering directly. ~34.3 s/photo on 4 CPU cores.
Weights chosen per fold: [{'street': {'weight': 0.25, 'smooth': 0.02}, 'everyday': {'weight': 0, 'smooth': 0.1}}, {'street': {'weight': 0.25, 'smooth': 0.02}, 'everyday': {'weight': 0, 'smooth': 0.1}}]. Tuned on all photos: street ClueWeights(weight=0.25, smooth=0.02), everyday ClueWeights(weight=0, smooth=0.1).

## im2gps (237 photos, 2 routed as street photos)

| | GeoGuessr avg | Median km | Country | ≤25 km | ≤200 km | ≤750 km |
|---|---|---|---|---|---|---|
| auto (current default) | 4,005 | 85.5 | 76.8% | 42.2% | 61.2% | 81.4% |
| auto + clues (2-fold CV) | 3,971 | 86.0 | 75.9% | 42.2% | 60.3% | 80.6% |
| auto + clues, best weight picked on these same photos (optimistic) | 4,012 | 85.4 | 78.5% | 42.6% | 61.2% | 81.9% |

GeoGuessr gain per photo: -34.3 (95% bootstrap CI -89.3 to -1.9).
Clue reader alone names the right country: 60.3% after listing clues, 58.2% answering directly. ~30.7 s/photo on 4 CPU cores.
Weights chosen per fold: [{'street': {'weight': 0, 'smooth': 0.02}, 'everyday': {'weight': 1.5, 'smooth': 0.1}}, {'street': {'weight': 0, 'smooth': 0.02}, 'everyday': {'weight': 0, 'smooth': 0.02}}]. Tuned on all photos: street ClueWeights(weight=0, smooth=0.02), everyday ClueWeights(weight=0.5, smooth=0.02).
