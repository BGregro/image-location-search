# geolocate-place with mp16: groups of im2gps3k photos

626 groups from 135 photographers, 1824 photos (sizes: 2 photos: 322, 3 photos: 142, 4 photos: 56, 5 photos: 106). Photos in a group: same photographer, true locations within 1 km of each other. Reranker out of fold (5 folds by photographer). Neighbours: `mp16_neighbours_compact512.jsonl`.

## all groups (626)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| place, auto (default) | 4,106 | 21.6 | – | 11.7% | 52.4% | 66.8% | 82.7% | 91.5% |
| place, mp16 | 4,134 | 15.5 | – | 19.2% | 53.7% | 69.2% | 83.2% | 91.5% |
| place, mp16 (share 0.5) | 4,192 | 18.7 | – | 14.7% | 56.2% | 71.2% | 84.5% | 92.2% |
| single photo, auto | 3,529 | 182.5 | – | 13.9% | 35.8% | 51.1% | 68.8% | 85.0% |
| single photo, mp16 | 3,603 | 114.7 | – | 15.0% | 43.0% | 54.2% | 70.8% | 84.8% |

| GeoGuessr gain per group | mean | 95% range, resampling photographers | 95% range, resampling groups |
|---|---|---|---|
| place, mp16 vs place, auto (default) | +28.8 | -44.9 to +94.9 | -44.8 to +107.2 |
| place, mp16 (share 0.5) vs place, auto (default) | +86.1 | +32.3 to +139.3 | +24.5 to +152.6 |
| place, mp16 (share 0.5) vs single photo, mp16 | +589.0 | +458.8 to +746.3 | +471.3 to +711.0 |
| place, auto (default) vs single photo, auto | +576.5 | +452.0 to +721.7 | +453.5 to +701.7 |

## groups of outdoor photos only (407)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| place, auto (default) | 4,141 | 23.3 | – | 12.3% | 50.9% | 68.6% | 84.3% | 91.4% |
| place, mp16 | 4,151 | 18.5 | – | 17.9% | 52.8% | 71.5% | 83.5% | 91.2% |
| place, mp16 (share 0.5) | 4,179 | 20.0 | – | 15.2% | 54.1% | 71.7% | 84.5% | 91.4% |
| single photo, auto | 3,642 | 136.9 | – | 13.8% | 36.4% | 54.8% | 71.3% | 87.0% |
| single photo, mp16 | 3,724 | 100.6 | – | 14.5% | 42.8% | 57.7% | 73.7% | 87.2% |

| GeoGuessr gain per group | mean | 95% range, resampling photographers | 95% range, resampling groups |
|---|---|---|---|
| place, mp16 vs place, auto (default) | +9.7 | -61.4 to +72.5 | -71.5 to +93.0 |
| place, mp16 (share 0.5) vs place, auto (default) | +38.5 | -22.0 to +93.2 | -25.8 to +103.7 |
| place, mp16 (share 0.5) vs single photo, mp16 | +455.4 | +320.1 to +609.8 | +318.0 to +593.4 |
| place, auto (default) vs single photo, auto | +499.0 | +366.8 to +649.8 | +351.8 to +641.7 |
