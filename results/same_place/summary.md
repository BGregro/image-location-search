## Several photos of one place (200 test places, OSV-5M)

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
