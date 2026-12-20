# MP16 lookup (4.1M Flickr photos, G3's index): does it help?

Fixed setting (what `--method mp16` would ship): everyday weight 0.2 tuned on all of im2gps3k, street weight 0 tuned on all of osv5m_sample. On those sets the fixed row is in-sample; elsewhere it is a clean test.

Checks (overlap with G3's own neighbours, neighbours near the truth vs chance, leakage) and cost: [checks.md](checks.md).

## im2gps3k: all, 2997 photos (19 routed as street photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| auto (default) | 3,482 | 213.6 | 67.7% | 13.3% | 32.8% | 49.2% | 68.0% | 84.0% |
| mp16 alone | 3,242 | 277.5 | 61.3% | 11.9% | 35.3% | 46.7% | 62.3% | 78.1% |
| auto + mp16 (2-fold CV) | 3,495 | 201.5 | 67.7% | 13.5% | 34.4% | 49.8% | 68.2% | 84.0% |
| auto + mp16 (fixed setting, in-sample) | 3,495 | 201.5 | 67.7% | 13.5% | 34.4% | 49.8% | 68.2% | 84.0% |

GeoGuessr gain per photo, 2-fold CV: +13.3 (95% bootstrap range +7.2 to +20.3); fixed setting: +13.3 (+7.2 to +20.3).

## im2gps3k: outdoor (prob_indoor < 0.5), 2467 photos (19 routed as street photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| auto (default) | 3,632 | 151.4 | 69.7% | 14.4% | 35.4% | 53.3% | 71.9% | 85.9% |
| mp16 alone | 3,423 | 188.4 | 64.2% | 12.1% | 37.9% | 50.8% | 66.6% | 81.2% |
| auto + mp16 (2-fold CV) | 3,647 | 137.5 | 69.7% | 14.6% | 37.2% | 54.0% | 72.1% | 85.9% |
| auto + mp16 (fixed setting, in-sample) | 3,647 | 137.5 | 69.7% | 14.6% | 37.2% | 54.0% | 72.1% | 85.9% |

GeoGuessr gain per photo, 2-fold CV: +15.0 (95% bootstrap range +7.9 to +22.6); fixed setting: +15.0 (+7.9 to +22.6).

Weights chosen per fold (im2gps3k): [{'street': 0, 'everyday': 0.2}, {'street': 0.5, 'everyday': 0.2}]

## im2gps: all, 237 photos (2 routed as street photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| auto (default) | 4,005 | 85.5 | 76.8% | 17.3% | 42.2% | 61.2% | 81.4% | 93.2% |
| mp16 alone | 3,681 | 47.1 | 68.8% | 14.8% | 47.3% | 58.6% | 70.0% | 86.1% |
| auto + mp16 (2-fold CV) | 4,012 | 76.9 | 77.2% | 17.7% | 45.1% | 62.0% | 81.4% | 93.2% |
| auto + mp16 (fixed setting) | 4,012 | 76.9 | 77.2% | 17.7% | 45.1% | 62.0% | 81.4% | 93.2% |

GeoGuessr gain per photo, 2-fold CV: +6.9 (95% bootstrap range -5.8 to +20.5); fixed setting: +6.9 (-5.8 to +20.5).

Weights chosen per fold (im2gps): [{'street': 0, 'everyday': 0.2}, {'street': 0, 'everyday': 0.2}]

## osv5m_sample: all, 500 photos (494 routed as street photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| auto (default) | 3,953 | 86.4 | 79.8% | 0.0% | 30.2% | 62.2% | 79.8% | 91.2% |
| mp16 alone | 2,179 | 1,187.6 | 38.4% | 0.2% | 1.6% | 9.0% | 37.2% | 68.2% |
| auto + mp16 (2-fold CV) | 3,949 | 87.0 | 79.6% | 0.0% | 30.0% | 62.2% | 79.8% | 91.2% |
| auto + mp16 (fixed setting, in-sample) | 3,953 | 86.4 | 79.8% | 0.0% | 30.2% | 62.2% | 79.8% | 91.2% |

GeoGuessr gain per photo, 2-fold CV: -3.8 (95% bootstrap range -9.4 to +0.0); fixed setting: +0.0 (+0.0 to +0.0).

Weights chosen per fold (osv5m_sample): [{'street': 0, 'everyday': 0}, {'street': 0, 'everyday': 1.5}]
