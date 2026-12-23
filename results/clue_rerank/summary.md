# Clues in the reranker, and an honest confidence

**Short version**
- **Clues and place names in the `mp16` reranker: did not win, not shipped.** +16 GeoGuessr points on 1,000 photos with a 95% range that includes zero, and 43 points *worse* on Im2GPS. There is no `--clues` option; `mp16` is unchanged.
- **Honest confidence: won, shipped.** `geolocate-place` and `geolocate-collection` said 55% where 33% (masked) and 37% (unmasked) of guesses were within 25 km. Calibrated on the evidence share and the masked fraction, they now say 33% and 38%. No guess changes.

Deviations from the plan are in [NOTES.md](NOTES.md).

## Parts 1 and 2: clues in the reranker

**Data.** 1,000 random outdoor photos of im2gps3k (seed 0, Prob_indoor < 0.5), 156 photographers. Clue reader: Qwen3.5-2B on the CPU, 2 processes x 2 threads, median 147 s per photo per process (about 20.5 hours in all). Each photo got two passes: one for clues and the country, one for the text.

| | 1,000 photos | Im2GPS (237) |
|---|---|---|
| text read | 257 | 56 |
| a place name read | 86 | 13 |

**Quality of what was read (1,000 photos).**
- Of the 86 photos with a place name, only 17 had one within 25 km of the true place (17 of 124 names). Most others are ordinary words or brands that are also town names: Welcome, Store, Plaza, Toyota.
- The clue reader's top country is right for 57% of the photos; `auto` gets 71%.
- Place names as extra candidates raise the share of photos with any candidate within 25 km only from 58.6% to 58.9%.

**Method.** Logistic regression as in the shipped reranker, 5-fold cross-validation split by photographer. New features: the reader's probability for the candidate's country, whether its top country agrees with StreetCLIP's, distance to the nearest place name read, that place's photo density (stand-in for population), and a "no text" flag. Row 2 was trained on all of im2gps3k, these photos included, so it is flattering here. For Im2GPS, rows 3-5 were trained on the 1,000 photos.

**Verdict.** The rule was: row 4 or 5 beats row 3 with a 95% range above zero, and Im2GPS does not get worse beyond chance. Both conditions fail.

| gain vs row 3 (95% range) | 1,000 photos | Im2GPS |
|---|---|---|
| 4. clue features | +15.8 (-6.2 to +39.4) | **-42.7 (-101.7 to -4.7)** |
| 5. + place-name candidates | +16.1 (-6.7 to +40.4) | **-42.8 (-101.8 to -4.8)** |

On the 86 photos with a place name, clue features gain +116.5, but the range is -52.6 to +309.3: a hint, not a result. The Im2GPS loss comes from about 4% of the photos, nearly all without text; probably the reader's wrong country answers, but I did not check photo by photo.

### All tables

### im2gps3k, 5-fold CV by photographer: all (1000 photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| 1. auto | 3,637 | 158.2 | 71.1% | 14.7% | 34.9% | 53.4% | 72.6% | 85.6% |
| 2. mp16 reranker as shipped | 3,713 | 101.7 | 72.7% | 15.2% | 42.1% | 56.7% | 74.6% | 85.4% |
| 3. retrained, no clues | 3,696 | 101.7 | 72.1% | 15.5% | 42.1% | 56.5% | 73.9% | 85.2% |
| 4. + clue features | 3,712 | 100.6 | 73.1% | 15.5% | 42.3% | 56.9% | 74.0% | 85.5% |
| 5. + clue features + place-name candidates | 3,712 | 100.8 | 73.2% | 15.5% | 42.3% | 56.8% | 74.0% | 85.5% |

| GeoGuessr per photo vs row 3 | gain | 95% range | resampling photographers | guesses changed |
|---|---|---|---|---|
| 1. auto | -59.0 | -104.0 to -12.7 | -98.9 to -17.5 | 39% |
| 2. mp16 reranker as shipped | +17.4 | -5.4 to +40.1 | -5.3 to +41.2 | 7% |
| 4. + clue features | +15.8 | -6.2 to +39.4 | -7.2 to +38.7 | 6% |
| 5. + clue features + place-name candidates | +16.1 | -6.7 to +40.4 | -9.0 to +41.9 | 7% |

### im2gps3k, 5-fold CV by photographer: a place name was read (86 photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| 1. auto | 3,881 | 105.1 | 80.2% | 23.3% | 41.9% | 64.0% | 77.9% | 87.2% |
| 2. mp16 reranker as shipped | 3,943 | 17.5 | 83.7% | 25.6% | 53.5% | 62.8% | 79.1% | 88.4% |
| 3. retrained, no clues | 3,950 | 17.5 | 83.7% | 24.4% | 53.5% | 65.1% | 79.1% | 88.4% |
| 4. + clue features | 4,067 | 12.1 | 86.0% | 25.6% | 57.0% | 67.4% | 81.4% | 89.5% |
| 5. + clue features + place-name candidates | 4,031 | 12.1 | 86.0% | 26.7% | 57.0% | 66.3% | 80.2% | 89.5% |

| GeoGuessr per photo vs row 3 | gain | 95% range | resampling photographers | guesses changed |
|---|---|---|---|---|
| 1. auto | -69.1 | -285.9 to +148.3 | -190.5 to +95.7 | 38% |
| 2. mp16 reranker as shipped | -6.7 | -46.8 to +35.9 | -56.3 to +39.3 | 8% |
| 4. + clue features | +116.5 | -52.6 to +309.3 | -72.3 to +256.9 | 17% |
| 5. + clue features + place-name candidates | +81.0 | -110.9 to +291.3 | -151.7 to +240.3 | 19% |

### im2gps3k, 5-fold CV by photographer: text but no place name (171 photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| 1. auto | 3,895 | 98.5 | 77.2% | 17.5% | 40.4% | 59.1% | 78.4% | 90.6% |
| 2. mp16 reranker as shipped | 3,966 | 31.7 | 74.9% | 16.4% | 49.1% | 63.7% | 78.9% | 90.6% |
| 3. retrained, no clues | 3,959 | 31.7 | 73.1% | 18.1% | 49.1% | 63.2% | 78.4% | 90.6% |
| 4. + clue features | 3,969 | 31.7 | 74.3% | 17.5% | 49.1% | 63.7% | 78.4% | 90.6% |
| 5. + clue features + place-name candidates | 3,969 | 31.7 | 74.3% | 17.0% | 49.1% | 63.7% | 78.4% | 90.6% |

| GeoGuessr per photo vs row 3 | gain | 95% range | resampling photographers | guesses changed |
|---|---|---|---|---|
| 1. auto | -64.1 | -189.5 to +54.1 | -204.2 to +96.2 | 46% |
| 2. mp16 reranker as shipped | +7.5 | -30.4 to +51.8 | -13.0 to +43.2 | 6% |
| 4. + clue features | +10.5 | -29.4 to +52.5 | -26.6 to +60.2 | 6% |
| 5. + clue features + place-name candidates | +10.4 | -29.4 to +52.2 | -26.9 to +60.2 | 7% |

### im2gps3k, 5-fold CV by photographer: no text (743 photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| 1. auto | 3,549 | 181.7 | 68.6% | 13.1% | 32.8% | 50.9% | 70.7% | 84.3% |
| 2. mp16 reranker as shipped | 3,628 | 118.6 | 70.9% | 13.7% | 39.2% | 54.4% | 73.1% | 83.8% |
| 3. retrained, no clues | 3,606 | 119.7 | 70.5% | 13.9% | 39.2% | 54.0% | 72.3% | 83.6% |
| 4. + clue features | 3,611 | 119.7 | 71.3% | 13.9% | 39.0% | 54.1% | 72.1% | 83.8% |
| 5. + clue features + place-name candidates | 3,616 | 119.7 | 71.5% | 13.9% | 39.0% | 54.1% | 72.3% | 83.8% |

| GeoGuessr per photo vs row 3 | gain | 95% range | resampling photographers | guesses changed |
|---|---|---|---|---|
| 1. auto | -56.6 | -111.3 to -3.5 | -115.5 to -8.6 | 38% |
| 2. mp16 reranker as shipped | +22.5 | -4.3 to +52.3 | -9.1 to +52.7 | 7% |
| 4. + clue features | +5.3 | -12.7 to +26.1 | -14.6 to +25.5 | 5% |
| 5. + clue features + place-name candidates | +10.0 | -7.0 to +29.7 | -8.0 to +29.4 | 5% |

### Im2GPS (trained on the im2gps3k photos): all (237 photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| 1. auto | 4,005 | 85.5 | 76.8% | 17.3% | 42.2% | 61.2% | 81.4% | 93.2% |
| 2. mp16 reranker as shipped | 4,068 | 19.7 | 78.9% | 18.6% | 51.9% | 64.1% | 81.0% | 93.2% |
| 3. retrained, no clues | 4,066 | 20.1 | 78.5% | 18.1% | 51.5% | 64.1% | 81.0% | 93.2% |
| 4. + clue features | 4,023 | 20.1 | 78.1% | 18.1% | 51.1% | 63.3% | 79.7% | 92.4% |
| 5. + clue features + place-name candidates | 4,023 | 20.1 | 78.1% | 18.1% | 51.1% | 63.3% | 79.7% | 92.4% |

| GeoGuessr per photo vs row 3 | gain | 95% range | resampling photographers | guesses changed |
|---|---|---|---|---|
| 1. auto | -60.9 | -124.9 to -1.1 | -123.9 to -2.9 | 32% |
| 2. mp16 reranker as shipped | +2.6 | -1.3 to +8.0 | -1.3 to +8.1 | 5% |
| 4. + clue features | -42.7 | -101.7 to -4.7 | -96.8 to -4.6 | 4% |
| 5. + clue features + place-name candidates | -42.8 | -101.8 to -4.8 | -96.8 to -4.8 | 3% |

### Im2GPS (trained on the im2gps3k photos): a place name was read (13 photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| 1. auto | 4,206 | 62.3 | 92.3% | 15.4% | 46.2% | 76.9% | 84.6% | 92.3% |
| 2. mp16 reranker as shipped | 4,228 | 15.3 | 92.3% | 23.1% | 69.2% | 69.2% | 84.6% | 92.3% |
| 3. retrained, no clues | 4,228 | 15.3 | 92.3% | 23.1% | 69.2% | 69.2% | 84.6% | 92.3% |
| 4. + clue features | 4,228 | 15.3 | 92.3% | 23.1% | 69.2% | 69.2% | 84.6% | 92.3% |
| 5. + clue features + place-name candidates | 4,228 | 15.3 | 92.3% | 23.1% | 69.2% | 69.2% | 84.6% | 92.3% |

| GeoGuessr per photo vs row 3 | gain | 95% range | resampling photographers | guesses changed |
|---|---|---|---|---|
| 1. auto | -22.1 | -120.9 to +86.5 | -118.2 to +86.9 | 31% |
| 2. mp16 reranker as shipped | +0.0 | +0.0 to +0.0 | +0.0 to +0.0 | 0% |
| 4. + clue features | +0.0 | +0.0 to +0.0 | +0.0 to +0.0 | 0% |
| 5. + clue features + place-name candidates | +0.0 | +0.0 to +0.0 | +0.0 to +0.0 | 0% |

### Im2GPS (trained on the im2gps3k photos): text but no place name (43 photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| 1. auto | 4,337 | 32.8 | 88.4% | 20.9% | 48.8% | 65.1% | 93.0% | 97.7% |
| 2. mp16 reranker as shipped | 4,410 | 3.1 | 88.4% | 25.6% | 58.1% | 69.8% | 93.0% | 97.7% |
| 3. retrained, no clues | 4,396 | 3.1 | 88.4% | 25.6% | 55.8% | 69.8% | 93.0% | 97.7% |
| 4. + clue features | 4,395 | 3.1 | 88.4% | 25.6% | 55.8% | 69.8% | 93.0% | 97.7% |
| 5. + clue features + place-name candidates | 4,395 | 3.1 | 88.4% | 25.6% | 55.8% | 69.8% | 93.0% | 97.7% |

| GeoGuessr per photo vs row 3 | gain | 95% range | resampling photographers | guesses changed |
|---|---|---|---|---|
| 1. auto | -58.6 | -150.9 to +12.1 | -148.3 to +16.7 | 30% |
| 2. mp16 reranker as shipped | +13.6 | +0.0 to +40.2 | +0.0 to +40.2 | 5% |
| 4. + clue features | -0.9 | -2.7 to +0.0 | -2.7 to +0.0 | 2% |
| 5. + clue features + place-name candidates | -0.9 | -2.7 to +0.0 | -2.7 to +0.0 | 2% |

### Im2GPS (trained on the im2gps3k photos): no text (181 photos)

| | GeoGuessr avg | Median km | Country | ≤1 km | ≤25 km | ≤200 km | ≤750 km | ≤2,500 km |
|---|---|---|---|---|---|---|---|---|
| 1. auto | 3,911 | 96.1 | 72.9% | 16.6% | 40.3% | 59.1% | 78.5% | 92.3% |
| 2. mp16 reranker as shipped | 3,976 | 27.4 | 75.7% | 16.6% | 49.2% | 62.4% | 77.9% | 92.3% |
| 3. retrained, no clues | 3,976 | 27.4 | 75.1% | 16.0% | 49.2% | 62.4% | 77.9% | 92.3% |
| 4. + clue features | 3,920 | 27.5 | 74.6% | 16.0% | 48.6% | 61.3% | 76.2% | 91.2% |
| 5. + clue features + place-name candidates | 3,920 | 27.5 | 74.6% | 16.0% | 48.6% | 61.3% | 76.2% | 91.2% |

| GeoGuessr per photo vs row 3 | gain | 95% range | resampling photographers | guesses changed |
|---|---|---|---|---|
| 1. auto | -64.3 | -146.6 to +11.4 | -148.7 to +10.7 | 32% |
| 2. mp16 reranker as shipped | +0.1 | -2.6 to +2.7 | -2.7 to +2.7 | 6% |
| 4. + clue features | -55.7 | -124.6 to -7.1 | -121.0 to -5.3 | 4% |
| 5. + clue features + place-name candidates | -55.9 | -124.8 to -7.1 | -121.0 to -5.4 | 4% |

Coefficients (standardised features):

| feature | retrained | clues | places |
|---|---|---|---|
| auto_logp | +0.281 | +0.226 | +0.243 |
| auto_rank | +0.164 | +0.171 | +0.174 |
| mp16_mass | +0.605 | +0.612 | +0.617 |
| mp16_rank | +0.068 | +0.073 | +0.077 |
| is_mp16 | -0.331 | -0.259 | -0.156 |
| near10 | +2.772 | +2.774 | +2.795 |
| near50 | +0.409 | +0.332 | +0.333 |
| log_dist_auto_top | -0.646 | -0.670 | -0.683 |
| country_logp | +0.342 | +0.260 | +0.265 |
| top1_sim_x_mp16 | +0.417 | +0.380 | +0.322 |
| top5_sim_x_mp16 | +0.028 | +0.002 | -0.025 |
| agree25_x_mp16 | +0.005 | +0.015 | +0.019 |
| agree200_x_mp16 | -0.158 | -0.163 | -0.167 |
| top1_sim_x_near10 | -1.393 | -1.360 | -1.386 |
| agree25_x_near10 | -0.465 | -0.461 | -0.470 |
| vlm_logp | – | +0.161 | +0.160 |
| vlm_top | – | +0.025 | +0.030 |
| agree_x_vlm_logp | – | +0.174 | +0.162 |
| agree_x_country_logp | – | -0.155 | -0.137 |
| place_log_km | – | -0.163 | -0.161 |
| place_near | – | -0.280 | -0.202 |
| place_near_x_density | – | +0.496 | +0.449 |
| no_text_x_mp16 | – | -0.027 | -0.036 |
| no_text_x_auto_logp | – | +0.067 | +0.051 |
| is_place | – | – | -0.126 |

## Part 3: honest confidence

**Data.** 600 im2gps3k photos with people, masked with grey and unmasked, method `auto`. Also 95 groups of 2-5 of them (235 photos; same photographer, within 1 km), handled as `geolocate-collection` does.

**What was wrong.** The printed confidence was the share of the evidence within 25 km of the guess. That is overconfident on every kind of photo, and most of all with a large masked part (49% said, 22% right above 25% masked).

**The fix** ([calibration.py](../../src/geolocate/calibration.py)). A logistic curve on the log-odds of that share plus the masked fraction, tested out of fold by photographer. Over all 1,390 records, log loss falls from 0.659 to 0.482 with the share alone and to 0.478 with the masked fraction. Confidence now means "chance of being within 25 km". The label rules are the same; they use the new number.

| single photos | within 25 km | said before | says now |
|---|---|---|---|
| unmasked | 37% | 55% | 38% |
| masked | 33% | 55% | 33% |
| over 25% masked | 22% | 49% | 23% |

| groups, "high" label | n | within 25 km |
|---|---|---|
| unmasked, before | 56 | 57% |
| unmasked, now | 34 | 62% |
| masked, before | 50 | 62% |
| masked, now | 21 | 71% |

**Photos the calibration was not fitted on** (single, unmasked):

| photos | n | within 25 km | mean confidence before → after | calibration error before → after | log loss before → after |
|---|---|---|---|---|---|
| Im2GPS, auto | 237 | 47% | 55% → 38% | 0.116 → 0.093 | 0.545 → 0.523 |
| OSV-5M street photos, auto | 500 | 31% | 64% → 42% | 0.330 → 0.112 | 0.949 → 0.585 |
| im2gps3k, other photographers, auto | 293 | 35% | 49% → 34% | 0.157 → 0.078 | 0.554 → 0.462 |
| im2gps3k, other photographers, mp16 | 293 | 38% | 49% → 34% | 0.116 → 0.046 | 0.525 → 0.466 |

**Limits.**
- There are few groups. Masked groups are now a little underconfident (36% said, 45% right), and "low" and "medium" are right more often than their confidence says.
- Street photos are still overconfident (42% said, 31% right).
- For `mp16` only unmasked photos were checked. Groups with document text were not measured.
- Neighbourhood output (opt-in) needs a "high" label, so it will appear for fewer groups. Its own 1 km confidence is not calibrated.

**Test collection** (3 PDFs, 107 photos, cached, `--method auto`): the same 27 groups with the same guesses.

| label | before | now |
|---|---|---|
| high | 5 | 3 |
| medium | 5 | 5 |
| low | 17 | 19 |

Two groups went from high to medium and two from medium to low. The garden placed in Nairobi stays "medium", but its confidence drops from 78% to 41%.

### Before

#### Before: single photos

**unmasked** (mean confidence 55.0%, within 25 km 36.5%, calibration error 0.185, log loss 0.605)

| photos | n | mean confidence | ≤25 km | ≤200 km | country |
|---|---|---|---|---|---|
| label low | 600 | 55% | 36% | 47% | 68% |
| label medium | 0 | – | – | – | – |
| label high | 0 | – | – | – | – |
| confidence 0%–30% | 189 | 13% | 10% | 30% | 58% |
| confidence 30%–50% | 89 | 40% | 21% | 33% | 61% |
| confidence 50%–100% | 322 | 83% | 57% | 62% | 76% |
| decile 1 | 60 | 4% | 3% | 23% | 62% |
| decile 2 | 60 | 12% | 12% | 35% | 52% |
| decile 3 | 60 | 22% | 12% | 30% | 60% |
| decile 4 | 60 | 35% | 18% | 27% | 55% |
| decile 5 | 60 | 49% | 23% | 38% | 65% |
| decile 6 | 60 | 64% | 33% | 42% | 68% |
| decile 7 | 60 | 80% | 30% | 35% | 57% |
| decile 8 | 60 | 89% | 58% | 67% | 85% |
| decile 9 | 60 | 95% | 78% | 80% | 83% |
| decile 10 | 60 | 99% | 97% | 97% | 95% |

**masked** (mean confidence 55.4%, within 25 km 33.2%, calibration error 0.222, log loss 0.655)

| photos | n | mean confidence | ≤25 km | ≤200 km | country |
|---|---|---|---|---|---|
| label low | 600 | 55% | 33% | 42% | 60% |
| label medium | 0 | – | – | – | – |
| label high | 0 | – | – | – | – |
| confidence 0%–30% | 185 | 14% | 6% | 22% | 49% |
| confidence 30%–50% | 87 | 40% | 18% | 26% | 48% |
| confidence 50%–100% | 328 | 83% | 52% | 57% | 70% |
| decile 1 | 60 | 5% | 3% | 22% | 43% |
| decile 2 | 60 | 14% | 8% | 23% | 58% |
| decile 3 | 60 | 22% | 8% | 23% | 47% |
| decile 4 | 60 | 36% | 12% | 18% | 40% |
| decile 5 | 60 | 50% | 30% | 37% | 55% |
| decile 6 | 60 | 65% | 25% | 30% | 55% |
| decile 7 | 60 | 79% | 40% | 50% | 68% |
| decile 8 | 60 | 89% | 42% | 48% | 63% |
| decile 9 | 60 | 96% | 70% | 73% | 80% |
| decile 10 | 60 | 99% | 93% | 93% | 92% |
| 0%–10% masked | 190 | 61% | 43% | 54% | 74% |
| 10%–25% masked | 157 | 59% | 39% | 46% | 62% |
| 25%–100% masked | 253 | 49% | 22% | 30% | 49% |

#### Before: groups of photos

**unmasked** (mean confidence 61.5%, within 25 km 42.1%, calibration error 0.247, log loss 0.888)

| photos | n | mean confidence | ≤25 km | ≤200 km | country |
|---|---|---|---|---|---|
| label low | 34 | 28% | 21% | 38% | 59% |
| label medium | 5 | 35% | 20% | 20% | 60% |
| label high | 56 | 84% | 57% | 66% | 86% |
| confidence 0%–30% | 26 | 16% | 23% | 42% | 54% |
| confidence 30%–50% | 7 | 37% | 14% | 14% | 57% |
| confidence 50%–100% | 62 | 84% | 53% | 63% | 85% |

**masked** (mean confidence 60.3%, within 25 km 45.3%, calibration error 0.175, log loss 0.801)

| photos | n | mean confidence | ≤25 km | ≤200 km | country |
|---|---|---|---|---|---|
| label low | 34 | 37% | 24% | 32% | 50% |
| label medium | 11 | 42% | 36% | 45% | 64% |
| label high | 50 | 80% | 62% | 68% | 82% |
| confidence 0%–30% | 19 | 15% | 21% | 32% | 42% |
| confidence 30%–50% | 16 | 43% | 31% | 38% | 50% |
| confidence 50%–100% | 60 | 79% | 57% | 63% | 82% |
| 0%–10% masked | 12 | 66% | 75% | 75% | 75% |
| 10%–25% masked | 33 | 63% | 58% | 58% | 64% |
| 25%–100% masked | 50 | 57% | 30% | 44% | 70% |

### After

#### After: single photos

**unmasked** (mean confidence 38.1%, within 25 km 36.5%, calibration error 0.047, log loss 0.462)

| photos | n | mean confidence | ≤25 km | ≤200 km | country |
|---|---|---|---|---|---|
| label low | 600 | 38% | 36% | 47% | 68% |
| label medium | 0 | – | – | – | – |
| label high | 0 | – | – | – | – |
| confidence 0%–30% | 296 | 15% | 14% | 31% | 59% |
| confidence 30%–50% | 101 | 39% | 26% | 33% | 58% |
| confidence 50%–100% | 203 | 71% | 74% | 78% | 86% |
| decile 1 | 60 | 5% | 3% | 23% | 63% |
| decile 2 | 60 | 10% | 13% | 35% | 53% |
| decile 3 | 60 | 15% | 12% | 30% | 57% |
| decile 4 | 60 | 20% | 18% | 27% | 55% |
| decile 5 | 60 | 27% | 25% | 42% | 67% |
| decile 6 | 60 | 35% | 32% | 40% | 67% |
| decile 7 | 60 | 48% | 28% | 33% | 57% |
| decile 8 | 60 | 59% | 62% | 68% | 87% |
| decile 9 | 60 | 72% | 73% | 77% | 80% |
| decile 10 | 60 | 91% | 98% | 98% | 97% |

**masked** (mean confidence 32.9%, within 25 km 33.2%, calibration error 0.029, log loss 0.443)

| photos | n | mean confidence | ≤25 km | ≤200 km | country |
|---|---|---|---|---|---|
| label low | 600 | 33% | 33% | 42% | 60% |
| label medium | 0 | – | – | – | – |
| label high | 0 | – | – | – | – |
| confidence 0%–30% | 332 | 13% | 12% | 24% | 48% |
| confidence 30%–50% | 118 | 39% | 42% | 50% | 70% |
| confidence 50%–100% | 150 | 73% | 72% | 75% | 80% |
| decile 1 | 60 | 3% | 5% | 15% | 42% |
| decile 2 | 60 | 7% | 5% | 18% | 52% |
| decile 3 | 60 | 10% | 7% | 25% | 47% |
| decile 4 | 60 | 14% | 12% | 27% | 40% |
| decile 5 | 60 | 21% | 27% | 28% | 52% |
| decile 6 | 60 | 29% | 27% | 38% | 57% |
| decile 7 | 60 | 38% | 35% | 42% | 73% |
| decile 8 | 60 | 50% | 55% | 60% | 67% |
| decile 9 | 60 | 67% | 68% | 73% | 87% |
| decile 10 | 60 | 89% | 92% | 92% | 87% |
| 0%–10% masked | 190 | 43% | 43% | 54% | 74% |
| 10%–25% masked | 157 | 37% | 39% | 46% | 62% |
| 25%–100% masked | 253 | 23% | 22% | 30% | 49% |

#### After: groups of photos

**unmasked** (mean confidence 44.9%, within 25 km 42.1%, calibration error 0.112, log loss 0.625)

| photos | n | mean confidence | ≤25 km | ≤200 km | country |
|---|---|---|---|---|---|
| label low | 44 | 20% | 25% | 39% | 64% |
| label medium | 17 | 39% | 47% | 71% | 82% |
| label high | 34 | 79% | 62% | 65% | 85% |
| confidence 0%–30% | 38 | 16% | 26% | 39% | 61% |
| confidence 30%–50% | 21 | 39% | 38% | 62% | 81% |
| confidence 50%–100% | 36 | 79% | 61% | 64% | 86% |

**masked** (mean confidence 35.5%, within 25 km 45.3%, calibration error 0.130, log loss 0.648)

| photos | n | mean confidence | ≤25 km | ≤200 km | country |
|---|---|---|---|---|---|
| label low | 59 | 20% | 31% | 41% | 59% |
| label medium | 15 | 37% | 67% | 67% | 73% |
| label high | 21 | 77% | 71% | 76% | 90% |
| confidence 0%–30% | 54 | 16% | 30% | 39% | 56% |
| confidence 30%–50% | 16 | 37% | 62% | 69% | 75% |
| confidence 50%–100% | 25 | 77% | 68% | 72% | 92% |
| 0%–10% masked | 12 | 39% | 75% | 75% | 75% |
| 10%–25% masked | 33 | 41% | 58% | 58% | 64% |
| 25%–100% masked | 50 | 31% | 30% | 44% | 70% |

### Check on photos the calibration was not fitted on (single photos, unmasked)

| photos | n | within 25 km | mean confidence before → after | calibration error before → after | log loss before → after |
|---|---|---|---|---|---|
| Im2GPS, auto | 237 | 47% | 55% → 38% | 0.116 → 0.093 | 0.545 → 0.523 |
| OSV-5M street photos, auto | 500 | 31% | 64% → 42% | 0.330 → 0.112 | 0.949 → 0.585 |
| im2gps3k, other photographers, auto | 293 | 35% | 49% → 34% | 0.157 → 0.078 | 0.554 → 0.462 |
| im2gps3k, other photographers, mp16 | 293 | 38% | 49% → 34% | 0.116 → 0.046 | 0.525 → 0.466 |

## Reproduce

```bash
python scripts/cache_clue_text.py run --data data/im2gps3k                  # ~20 h with --shard 0/2 and 1/2 in parallel; resumable
python scripts/cache_clue_text.py run --data data/im2gps --all --text-only  # ~1.6 h
python scripts/eval_clue_rerank.py
python scripts/cache_masked_evidence.py                                     # ~1 h; resumable
python scripts/eval_confidence.py --check
```
