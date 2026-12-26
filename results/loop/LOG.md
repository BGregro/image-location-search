# Improvement loop: log

DEV 1,732 photos (142 photographers), LOCKED 735 photos (49 photographers), split by photographer, seed 0.

Known limits, noted before the first idea:
- The existing features, mp16 weights and default settings were developed on all of im2gps3k, LOCKED photos included. LOCKED is fresh only for what this loop adds.
- `results/loop/split.json` stays local (it lists dataset ids); `loop_score.py split` rebuilds it exactly.

| round | idea | DEV GeoGuessr | <=25 km | gain vs best (95%) | second seed | OSV-5M | Im2GPS | verdict | minutes |
|---|---|---|---|---|---|---|---|---|---|
| 0 | BASELINE (mp16 reranker retrained on DEV) | 3,701.4 | 43.0% | - | 3,698.8 | 3,951.3 | 4,045.0 | - | 40 |
| 1 | pooled map of all sources + expected-score decision | 3,836.3 | 43.0% | +134.8 (+90 to +180) | +135.2 | +4.2 (-1 to +12) | +39.6 (-52 to +130) | KEPT | 20 |
| 2 | every source scores every candidate point (density fields) | 3,859.4 | 44.5% | +23.2 (-14 to +60) | +5.1 | +0.9 (+0 to +3) | +5.0 (-40 to +56) | dropped | 45 |
| 3 | region classifier trained on 2.8M MP16 vectors, as fields (also tried as a source and with averaged fits: +19 to +43) | 3,870.9 | 44.4% | +34.7 (-1 to +70) | +19.8 | -2.9 (-9 to +1) | +23.5 (-51 to +97) | dropped | 65 |
| 4 | StreetCLIP zero-shot over 8,997 city names + region classifier, as sources and fields | 3,867.7 | 44.2% | +31.4 (-11 to +72) | +27.2 | -3.6 (-13 to +4) | +15.1 (-83 to +110) | dropped | 50 |
| 5 | likelihood training of the map (mean of 5 fits) with the round 3-4 sources: classifier and StreetCLIP city names; 3 variants tried | 3,902.6 | 45.2% | +66.3 (+26 to +107) | +65.6 | -2.2 (-9 to +2) | +29.4 (-74 to +126) | KEPT | 85 |
| 6 | SigLIP2-giant city and country names as source and fields; 2 variants tried | 3,968.0 | 45.5% | +65.5 (+25 to +107) | +66.8 | +8.5 (+0 to +23) | +53.6 (-45 to +151) | KEPT | 60 |
| 7 | MetaCLIP 2 worldwide huge (378 px) city and country names as source and fields; 1 variant | 4,175.8 | 51.0% | +207.8 (+161 to +257) | +231.0 | -5.4 (-22 to +6) | +264.6 (+136 to +403) | KEPT | 225 |
| 8 | finer names for MetaCLIP 2: 15,013 towns and 1,674 regions; 1 variant | 4,177.8 | 51.4% | +1.9 (-16 to +20) | -0.3 | -1.3 (-5 to +1) | -6.6 (-44 to +26) | dropped | 45 |
| 9 | density fields (round 2) with likelihood training; 1 variant | 4,188.8 | 51.2% | +12.9 (-8 to +34) | +6.0 | +0.1 (-0 to +0) | -2.6 (-21 to +15) | dropped | 40 |
| 10 | MetaCLIP 2 worldwide giant (378 px) city and country names, on top of the huge one; 1 variant (features took over 7 hours, past the 4-hour round limit) | 4,253.8 | 53.1% | +78.0 (+42 to +114) | +62.9 | +2.9 (-5 to +14) | +3.8 (-53 to +61) | KEPT | 445 |
| 11 | 20,000 named sights from Wikidata for the giant MetaCLIP 2, as source and fields; 2 variants tried (the better one, with extra 10 km fields, is shown) | 4,268.9 | 53.9% | +15.1 (-7 to +38) | +16.1 | +0.3 (+0 to +1) | -15.4 (-74 to +32) | dropped | 75 |
| 12 | Perception Encoder G (Meta, 448 px, Apache 2.0) city and country names as source and fields; 1 variant (features took over 11 hours, past the 4-hour round limit) | 4,371.9 | 55.8% | +118.1 (+82 to +155) | +121.8 | +0.3 (-10 to +10) | +38.7 (-42 to +125) | KEPT | 729 |
| 13 | 20,000 Wikidata sights matched by both strong models (giant MetaCLIP 2 and Perception Encoder G), with 10 km fields: round 11 retried with the second model; 1 variant | 4,396.9 | 55.7% | +25.0 (+4 to +48) | +14.6 | +5.7 (-6 to +23) | +59.4 (+10 to +121) | KEPT | 115 |
| 14 | pooling weights that depend on how sure the models are; 6 variants tried on DEV, none better than the current map (the best confidence variant, sharpness per photo, is shown) | 4,392.6 | 55.6% | -4.3 (-20 to +11) | +0.1 | +0.1 (+0 to +0) | -24.7 (-55 to -4) | dropped | 35 |
| 15 | 1,435 states and regions in six everyday scenes for both strong models, as fields; 1 variant (DFN5B checked on 512 DEV photos before it and stopped) | 4,381.3 | 56.2% | -15.6 (-36 to +4) | -14.1 | -0.2 (-1 to +0) | -9.7 (-26 to +6) | dropped | 179 |
| 16 | simpler pooling: field weights that cannot be negative, fewer sources or fields; 5 variants tried, the best is shown | 4,394.3 | 55.7% | -2.6 (-24 to +18) | +8.4 | +0.2 (+0 to +0) | -29.5 (-71 to +7) | dropped | 25 |
| 17 | local-language city names (45 languages, 3,648 cities) for the giant MetaCLIP 2; 2 variants tried, the better one is shown | 4,397.8 | 56.3% | +0.8 (-8 to +9) | +11.0 | +0.2 (+0 to +1) | -11.2 (-37 to +3) | dropped | 33 |
| 18 | towns and regions for Perception Encoder G; 2 variants tried, the better one is shown | 4,399.3 | 56.1% | +2.4 (-14 to +19) | +14.5 | -0.3 (-1 to +0) | -17.6 (-43 to -1) | dropped | 157 |
