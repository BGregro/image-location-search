# Zoom in: does it help?

## osv5m_sample (200 photos, 198 routed as street photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km |
|---|---|---|---|---|---|---|---|
| auto (current default) | 4,185 | 69.0 | 85.0% | 0.0% | 32.0% | 67.0% | 86.5% |
| auto + zoom (2-fold CV) | 4,127 | 70.0 | 85.5% | 0.0% | 32.0% | 67.0% | 84.0% |

GeoGuessr gain per photo: -58.7 (95% bootstrap CI -143.8 to +5.5). Top guess changed on 67 of 200 photos.
~13.9 Mapillary photos per guess; 94.0 s/photo on the first run (fetching + embedding; cached after).
Settings chosen per fold: [{'street': {'weight': 20, 'snap_sim': 0.45166, 'snap_percentile': 50}, 'everyday': {'weight': 0, 'snap_sim': None, 'snap_percentile': None}}, {'street': {'weight': 0, 'snap_sim': 0.5016, 'snap_percentile': 75}, 'everyday': {'weight': 0, 'snap_sim': None, 'snap_percentile': None}}].

## im2gps (200 photos, 2 routed as street photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km |
|---|---|---|---|---|---|---|---|
| auto (current default) | 3,952 | 94.3 | 74.5% | 16.5% | 42.5% | 59.5% | 80.5% |
| auto + zoom (2-fold CV) | 3,954 | 85.4 | 74.5% | 16.5% | 43.5% | 61.0% | 79.0% |

GeoGuessr gain per photo: +1.2 (95% bootstrap CI -42.3 to +43.3). Top guess changed on 106 of 200 photos.
~13.7 Mapillary photos per guess; 69.3 s/photo on the first run (fetching + embedding; cached after).
Settings chosen per fold: [{'street': {'weight': 0, 'snap_sim': None, 'snap_percentile': None}, 'everyday': {'weight': 50, 'snap_sim': None, 'snap_percentile': None}}, {'street': {'weight': 0, 'snap_sim': None, 'snap_percentile': None}, 'everyday': {'weight': 2, 'snap_sim': None, 'snap_percentile': None}}].

## Settings tuned on all photos (copy into ZoomSettings)

`{'street': {'weight': 1, 'snap_sim': None, 'snap_percentile': None}, 'everyday': {'weight': 50, 'snap_sim': None, 'snap_percentile': None}}`
