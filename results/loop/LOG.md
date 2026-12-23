# Improvement loop: log

DEV 1,732 photos (142 photographers), LOCKED 735 photos (49 photographers), split by photographer, seed 0.

Known limits, noted before the first idea:
- The existing features, mp16 weights and default settings were developed on all of im2gps3k, LOCKED photos included. LOCKED is fresh only for what this loop adds.
- `results/loop/split.json` stays local (it lists dataset ids); `loop_score.py split` rebuilds it exactly.

| round | idea | DEV GeoGuessr | <=25 km | gain vs best (95%) | second seed | OSV-5M | Im2GPS | verdict | minutes |
|---|---|---|---|---|---|---|---|---|---|
| 0 | BASELINE (mp16 reranker retrained on DEV) | 3,701.4 | 43.0% | - | 3,698.8 | 3,951.3 | 4,045.0 | - | 40 |
| 1 | pooled map of all sources + expected-score decision | 3,836.3 | 43.0% | +134.8 (+90 to +180) | +135.2 | +4.2 (-1 to +12) | +39.6 (-52 to +130) | KEPT | 20 |
