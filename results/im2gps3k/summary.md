# Everyday photos: auto and its parts

## im2gps3k: all, 2997 photos (1% of all routed as street photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| **auto (default)** | 3,482 | 213.6 | 67.7% | 13.3% | 32.8% | 49.2% | 68.0% | 84.0% |
| GeoCLIP + StreetCLIP | 3,483 | 208.1 | 67.7% | 13.3% | 32.8% | 49.2% | 68.1% | 84.0% |
| GeoCLIP | 3,406 | 240.9 | 65.3% | 13.1% | 32.2% | 48.1% | 66.6% | 82.3% |
| street-photo lookup | 2,776 | 633.9 | 49.7% | 5.8% | 26.4% | 36.7% | 52.2% | 70.2% |

auto's GeoGuessr average, 95% bootstrap range: 3,416.6 to 3,544.0 (±64).

## im2gps3k: outdoor (prob_indoor < 0.5), 2467 photos (1% of all routed as street photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| **auto (default)** | 3,632 | 151.4 | 69.7% | 14.4% | 35.4% | 53.3% | 71.9% | 85.9% |
| GeoCLIP + StreetCLIP | 3,634 | 151.4 | 69.7% | 14.4% | 35.4% | 53.3% | 72.0% | 85.9% |
| GeoCLIP | 3,568 | 165.4 | 67.3% | 14.2% | 35.1% | 52.3% | 70.7% | 84.6% |
| street-photo lookup | 3,008 | 428.3 | 54.3% | 6.5% | 29.4% | 41.5% | 58.0% | 73.9% |

auto's GeoGuessr average, 95% bootstrap range: 3,568.4 to 3,697.6 (±65).

## im2gps: all, 237 photos (1% of all routed as street photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| **auto (default)** | 4,005 | 85.5 | 76.8% | 17.3% | 42.2% | 61.2% | 81.4% | 93.2% |
| GeoCLIP + StreetCLIP | 3,991 | 86.0 | 76.4% | 17.3% | 41.8% | 60.3% | 81.0% | 93.2% |
| GeoCLIP | 3,831 | 88.6 | 74.3% | 17.3% | 41.8% | 59.5% | 76.8% | 89.5% |
| street-photo lookup | 3,392 | 217.0 | 62.9% | 9.3% | 34.6% | 49.4% | 65.0% | 82.3% |

auto's GeoGuessr average, 95% bootstrap range: 3,825.5 to 4,182.9 (±179).
