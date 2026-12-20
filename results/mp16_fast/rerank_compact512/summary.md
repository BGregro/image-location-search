# auto + MP16: learned reranker vs the fixed weight

Candidates per everyday photo: auto's top 5 and MP16's top 5 vote clusters. Street-routed photos keep auto. im2gps3k: 5-fold cross-validation split by photographer (198 photographers). Other sets: trained on all of im2gps3k.

## im2gps3k (5-fold CV by photographer): all, 2997 photos

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| auto (default) | 3,482 | 213.6 | 67.7% | 13.3% | 32.8% | 49.2% | 68.0% | 84.0% |
| auto + mp16 (fixed 0.2) | 3,495 | 201.5 | 67.7% | 13.5% | 34.4% | 49.8% | 68.2% | 84.0% |
| rule baseline | 3,530 | 174.6 | 68.4% | 12.7% | 37.1% | 51.3% | 68.9% | 84.1% |
| learned reranker (logistic regression) | 3,552 | 152.1 | 68.8% | 14.0% | 39.3% | 52.2% | 69.6% | 84.0% |
| learned reranker (gradient boosting) | 3,551 | 142.7 | 68.3% | 14.1% | 40.0% | 52.8% | 69.6% | 83.6% |

| gain per photo (95% bootstrap range) | vs auto | vs auto + mp16 (fixed) |
|---|---|---|
| auto + mp16 (fixed 0.2) | +13.3 (+7.2 to +20.3) | – |
| rule baseline | +48.4 (+24.8 to +72.2) | +35.0 (+11.7 to +58.6) |
| learned reranker (logistic regression) | +70.1 (+46.2 to +96.2) | +56.8 (+33.7 to +81.5) |
| learned reranker (gradient boosting) | +68.9 (+30.0 to +111.1) | +55.6 (+16.1 to +98.1) |

## im2gps3k (5-fold CV by photographer): outdoor (prob_indoor < 0.5), 2467 photos

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| auto (default) | 3,632 | 151.4 | 69.7% | 14.4% | 35.4% | 53.3% | 71.9% | 85.9% |
| auto + mp16 (fixed 0.2) | 3,647 | 137.5 | 69.7% | 14.6% | 37.2% | 54.0% | 72.1% | 85.9% |
| rule baseline | 3,685 | 114.4 | 70.7% | 13.4% | 40.0% | 55.3% | 72.8% | 86.1% |
| learned reranker (logistic regression) | 3,709 | 102.2 | 71.1% | 14.9% | 42.2% | 56.5% | 73.7% | 86.0% |
| learned reranker (gradient boosting) | 3,724 | 95.0 | 70.7% | 14.8% | 42.8% | 57.2% | 74.1% | 86.0% |

| gain per photo (95% bootstrap range) | vs auto | vs auto + mp16 (fixed) |
|---|---|---|
| auto + mp16 (fixed 0.2) | +15.0 (+7.9 to +22.6) | – |
| rule baseline | +52.6 (+26.8 to +78.6) | +37.6 (+11.4 to +62.7) |
| learned reranker (logistic regression) | +76.9 (+47.5 to +104.0) | +61.8 (+34.1 to +88.3) |
| learned reranker (gradient boosting) | +91.3 (+47.4 to +133.3) | +76.3 (+31.6 to +117.8) |

## im2gps (trained on all of im2gps3k): all, 237 photos

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| auto (default) | 4,005 | 85.5 | 76.8% | 17.3% | 42.2% | 61.2% | 81.4% | 93.2% |
| auto + mp16 (fixed 0.2) | 4,012 | 76.9 | 77.2% | 17.7% | 45.1% | 62.0% | 81.4% | 93.2% |
| rule baseline | 4,040 | 27.2 | 77.6% | 14.8% | 49.8% | 64.1% | 80.6% | 92.8% |
| learned reranker (logistic regression) | 4,068 | 19.7 | 78.9% | 18.6% | 51.9% | 64.1% | 81.0% | 93.2% |
| learned reranker (gradient boosting) | 4,005 | 23.1 | 77.2% | 19.8% | 51.1% | 64.6% | 80.2% | 90.3% |

| gain per photo (95% bootstrap range) | vs auto | vs auto + mp16 (fixed) |
|---|---|---|
| auto + mp16 (fixed 0.2) | +6.9 (-5.8 to +20.5) | – |
| rule baseline | +35.3 (-36.1 to +107.4) | +28.4 (-42.4 to +98.7) |
| learned reranker (logistic regression) | +63.5 (+4.3 to +126.4) | +56.6 (-1.3 to +119.6) |
| learned reranker (gradient boosting) | -0.2 (-95.2 to +93.9) | -7.1 (-100.7 to +86.8) |

## osv5m_sample (trained on all of im2gps3k): all, 500 photos

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| auto (default) | 3,953 | 86.4 | 79.8% | 0.0% | 30.2% | 62.2% | 79.8% | 91.2% |
| auto + mp16 (fixed 0.2) | 3,953 | 86.4 | 79.8% | 0.0% | 30.2% | 62.2% | 79.8% | 91.2% |
| rule baseline | 3,953 | 86.4 | 79.8% | 0.0% | 30.2% | 62.2% | 79.8% | 91.2% |
| learned reranker (logistic regression) | 3,951 | 87.0 | 79.8% | 0.0% | 30.0% | 62.2% | 79.8% | 91.2% |
| learned reranker (gradient boosting) | 3,953 | 86.4 | 79.8% | 0.0% | 30.2% | 62.2% | 79.8% | 91.2% |

| gain per photo (95% bootstrap range) | vs auto | vs auto + mp16 (fixed) |
|---|---|---|
| auto + mp16 (fixed 0.2) | +0.0 (+0.0 to +0.0) | – |
| rule baseline | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) |
| learned reranker (logistic regression) | -1.2 (-3.6 to +0.0) | -1.2 (-3.6 to +0.0) |
| learned reranker (gradient boosting) | +0.4 (-1.0 to +2.0) | +0.4 (-1.0 to +2.0) |

Rule thresholds per fold (k of top-10 within 25 km, top-1 similarity): [(3, 1.9), (3, 2.375), (3, 2.45), (3, 2.45), (3, 1.9)]; on all of im2gps3k: (3, 1.9).

Logistic regression coefficients (standardised features, trained on all of im2gps3k):

| feature | coefficient |
|---|---|
| auto_logp | +0.297 |
| auto_rank | +0.177 |
| mp16_mass | +0.708 |
| mp16_rank | +0.168 |
| is_mp16 | -0.263 |
| near10 | +3.037 |
| near50 | +0.454 |
| log_dist_auto_top | -0.719 |
| country_logp | +0.309 |
| top1_sim_x_mp16 | +0.649 |
| top5_sim_x_mp16 | -0.201 |
| agree25_x_mp16 | +0.061 |
| agree200_x_mp16 | -0.136 |
| top1_sim_x_near10 | -1.861 |
| agree25_x_near10 | -0.454 |
