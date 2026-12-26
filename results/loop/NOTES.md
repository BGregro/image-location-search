# Improvement loop: notes

## How to run
- `scripts/loop_score.py` (frozen after round 0): split, folds, scoring. `python scripts/loop_score.py compare NEW BEST`.
- Predictions: `data/loop/preds/<name>.npz` with dev0, dev1 (out of fold, fold seeds 0 and 1), osv, im2gps (fitted on all DEV).
- `scripts/loop_baseline.py` = BASELINE. `scripts/loop_failures.py NAME` = error buckets.
- KEEP needs: 95% bootstrap over photos above 0 on DEV (seed 0), gain > 0 on seed 1, and no guard whose whole range is below 0.
- Clock: `logs/loop/clock.sh` adds a line per minute to `logs/loop/minutes` while the PC is on. Restart it after a reboot. Limit 48 h = 2,880 lines.

## Caches (data/loop, gitignored)
- `base_{dev,osv,im2gps}.npz` (`loop_cache.py`): truth, router, street neighbours, GeoCLIP top 1000, StreetCLIP countries, G3 query, 1,000 nearest MP16 photos.
- `feats_{set}/` (`loop_feats.py`): image features of SigLIP2-giant, SigLIP2-so400m and StreetCLIP, one file per batch.
- LOCKED photos are in none of them. Their inputs are computed once at the end.

## Failure study (BASELINE, DEV, 1,732 photos, 3,701 points)
| bucket | photos | points lost per photo (all DEV) |
|---|---|---|
| wrong country | 29.2% | 959 |
| right country, >200 km | 15.7% | 297 |
| 25-200 km | 12.1% | 36 |
| within 25 km | 43.0% | 7 |

| where the truth was, for misses | photos | lost |
|---|---|---|
| in a top 10 (GeoCLIP or MP16), not picked | 357 | 384 |
| only in a top 1000 | 522 | 720 |
| no candidate within 25 km | 109 | 188 |

- Some candidate is within 25 km for 94% of photos: selection is the problem, and mostly at country level.
- 40 photos drawn from the 300 worst: about half are generic (sky, plants, animals, lawns). Nobody can place those; only a
  better prior and hedging help. The rest show buildings, markets, mountains or costumes a stronger model may know.
- Refining positions inside 25-200 km can win at most 36 points.

## Ideas, ranked by expected gain
1. **Expected-score decision over a pooled map**: mix GeoCLIP, StreetCLIP, all 1,000 MP16 neighbours and street neighbours into one probability map, weights learned on DEV, and choose the point with the highest expected GeoGuessr score (+50 to +100).
2. **A region classifier trained on the 4.1M MP16 vectors** already on disk (G3 index + coordinates) (+30 to +100).
3. **SigLIP2-giant zero-shot over countries and cities** (weights on disk) (+30 to +100).
4. Flips and crops for the encoders (+10 to +40).
5. Boosting or an MLP on many more candidates with richer features (+20 to +60).
6. Router probability as a soft feature (+0 to +10).
7. Position refinement to the supporting neighbours (+0 to +10).

## Ranking after round 5
- Rounds 2-4 added sources but trained on the softened game score, which is noisy: gains of +20 to +35, all inside the chance range.
  Training on the likelihood of the true place (`loop_nll.py`) turned the same sources into +66. Keep this objective.
- A small MLP on top overfits (+46 to +53 against +66). Linear log-pooling is enough for 1,732 photos.
- Country right on DEV: StreetCLIP country prompts 55%, StreetCLIP city names 68%, region classifier 67.5%.
1. SigLIP2 giant and so400m city names (new encoders, independent errors).
2. A classifier on other image vectors, or trained longer or larger.
3. Flips and crops.
4. Density fields (round 2) again, now with the likelihood objective.
5. Router as a soft feature. 6. Position refinement.
- Run a map: `python scripts/loop_nll.py NAME SOURCES FIELDS BEST`; folds are saved in data/loop/runs/NAME.

## Ranking after round 6
- SigLIP2-giant alone is weaker than StreetCLIP (24.5% against 34% within 25 km) but adds +66: independent errors matter more than strength.
  SigLIP2-so400m on top adds nothing (same family).
1. Another independent encoder with city names (MetaCLIP 2 worldwide, if open and of reasonable size).
2. Crops and mirror (StreetCLIP and CLIP see only the centre square; photos are 4:3 or 3:2).
3. Density fields with the likelihood objective. 4. Larger classifier. 5. Router as a soft feature. 6. Position refinement.

## Ranking after round 7
- MetaCLIP 2 worldwide (facebook/metaclip-2-worldwide-huge-378, 7.4 GB, CC-BY-NC-4.0, about 7 s per photo on this CPU) alone beats every
  earlier map: 45% within 25 km and the right country for 82% on the first 512 DEV photos. In the map: +208, and +265 on Im2GPS.
1. MetaCLIP 2 on the two end squares of the photo (it sees only the centre square).
2. Finer names for MetaCLIP 2: 15,013 smaller towns and 1,674 regions (`loop_places2.py`).
3. The giant MetaCLIP 2 (14.5 GB, about 3x slower): try on a DEV sample first.
4. Density fields. 5. Router as a soft feature. 6. Position refinement: now worth more, since more photos are near the truth.
- CLIP and StreetCLIP crops: only view a is cached; paused, low priority now.

## Notes after round 9
- Crops, not scored as a round: averaging one end square into MetaCLIP 2 moves it from 4,044 to 4,048 points alone, likelihood unchanged. Stopped to save 3 hours.
- Router: only 15 DEV photos go to the street method, so changing it cannot show on DEV.
- 8-bit weights: 20% faster, features shift (cosine 0.96 to 0.98). Not used.
- Next: giant MetaCLIP 2 (14.5 GB, `loop_feats.py --models giant`, `loop_text.py embed giant`).

## Ranking after round 10
- The giant MetaCLIP 2 added +78 on top of the huge one (12.6 s per photo). The map now leans on its city names; most older sources got weights near zero.
- What is left: wrong country 18.0% of photos (499 points lost per photo), right country but over 200 km 11.4% (190), 25-200 km 17.5% (50).
1. Landmark names (Wikidata: sights, mountains, buildings with coordinates) for MetaCLIP 2, as source and fields: city names miss nature and sights.
2. Native-language and more prompts for city names. 3. Another independent encoder. 4. Boosting instead of the linear pooling. 5. Position refinement.

## Notes after round 11
- Named sights alone: 41.9% within 25 km on DEV against 48.7% for city names; in the map only +11 to +15 (inside chance), and slightly down on Im2GPS.
- Query for wikidata_sights.csv (https://qlever.dev/api/wikidata, 11 MB):
```
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?i (SAMPLE(?c) AS ?coord) (SAMPLE(?s) AS ?links) (SAMPLE(?n) AS ?name) (SAMPLE(?a) AS ?area) (SAMPLE(?k) AS ?country) (GROUP_CONCAT(DISTINCT ?t; separator="|") AS ?types) WHERE {
 ?i wdt:P625 ?c . ?i wikibase:sitelinks ?s . FILTER(?s >= 10)
 ?i rdfs:label ?n . FILTER(LANG(?n) = "en")
 OPTIONAL { ?i wdt:P131 ?pa . ?pa rdfs:label ?a . FILTER(LANG(?a) = "en") }
 OPTIONAL { ?i wdt:P17 ?pk . ?pk rdfs:label ?k . FILTER(LANG(?k) = "en") }
 OPTIONAL { ?i wdt:P31 ?pt . ?pt rdfs:label ?t . FILTER(LANG(?t) = "en") }
 MINUS { ?i wdt:P31/wdt:P279* wd:Q486972 } MINUS { ?i wdt:P31/wdt:P279* wd:Q56061 }
} GROUP BY ?i
```

## Round 12 (running)
- Perception Encoder (Meta, Apache 2.0, `loop_oc.py`; needs open_clip and timm in C:/Users/bodag/.cache/loop_pkgs). City names alone: the L model (2.7 GB, 2 s per photo)
  44% within 25 km on 512 DEV photos, like MetaCLIP 2 huge; the G model (9.7 GB, 17 s per photo) 49.2% and 4,330 points on 256 photos, better than MetaCLIP 2 giant (47.3%, 4,195).
- Images: `loop_oc.py images peg im2gps|osv|dev` (resumable), then `loop_nll.py idea12` with zp_peg and its five fields against idea10.
- `loop_locked.py check` reproduces every kept idea's Im2GPS picks from the saved models; LOCKED itself is untouched.

## Ranking after round 12
- Perception Encoder G added +118, the second largest step. All 1,732 DEV photos, city names alone: 49.1% within 25 km, 4,273 points.
- Left: wrong country 14.8% of photos (396 points per photo), right country over 200 km 11.1% (172), 25-200 km 18.2% (53).
1. Sights again, now from both strong models (the text takes 1.6 hours, no new image features). 2. Native-language names and more prompts.
3. Pooling: weights that depend on the photo, boosting. 4. Perception Encoder L as one more voice. 5. Position refinement.

## Ranking after round 13
- Sights from both strong models: +25 (lower bound +4, so close to chance), +15 on the second seed, +59 on Im2GPS. The same list with one model was dropped in round 11.
1. Pooling: let confidence decide the weights per photo (minutes, no new features). 2. One more independent encoder (DFN5B ViT-H 378 px, 4 GB), sample first.
3. Perception Encoder L. 4. Native-language names. 5. Position refinement.

## Notes after round 14
- Confidence-dependent shares, sharpness or field weights all raise the out-of-fold loss (0.827 to 0.836-0.868): too many numbers for 1,732 photos. A 4x stronger penalty on the field weights lowers the loss a little (0.824) with the same points.
- Next: DFN5B ViT-H (378 px, Apple, research licence apple-amlr, 4 GB) on 512 DEV photos.
- DFN5B, not scored as a round: 40.0% within 25 km alone, and it lowers the pooled map in every mix on 512 DEV photos (4,380 to 4,324 at best). Perception Encoder L lowers it too (4,365). Stopped; weights deleted.
- Next (round 15): 1,435 states and regions in six everyday scenes (`loop_scenes.py`), as fields only, for photos without a city or sight.

## Notes after round 15
- Region scenes: -16. More fields now cost more than they bring (36 already). Next (round 16): fewer or sign-constrained field weights.

## Notes after round 16
- Non-negative weights lower the out-of-fold loss (0.827 to 0.821) but not the score (-3). Dropping StreetCLIP and SigLIP2 altogether costs 3 points: they could go if speed matters.
- The pooling is saturated; only new information can help. Next (round 17): city names in the local language for the multilingual giant MetaCLIP 2.

## Notes after round 17
- Local-language names: alone 49.0% against 48.7% within 25 km, nothing in the map (+1, +11 on the second seed).
- Next (round 18): the undistorted centre square as a second view for Perception Encoder G, first on 160 DEV photos, then only for the photos the map is unsure about (17 s per photo).
- Centre square as a second view for Perception Encoder G, not scored as a round: on 160 DEV photos the likelihood loss changes by -0.007 (-0.036 to +0.019), and by +0.001 next to MetaCLIP 2 giant. Stopped.
- Round 18 instead: towns and regions (round 8's list) for Perception Encoder G, which profited more from the sights than MetaCLIP 2 did.

## Notes after round 18
- Towns and regions for Perception Encoder G: +2 (or -1 in place of the city list) on DEV, Im2GPS worse beyond chance. Fifth drop in a row, so finish rule (a) fired after 18 rounds and about 45 awake hours.
